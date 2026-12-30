// RUN: triton-opt %s -split-input-file --tritongpu-allocate-warp-groups --convert-scf-to-cf -allocate-shared-memory-ppu=compute-capability=90 -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -canonicalize -cse -convert-ppu-gpu-to-llvm -convert-warp-specialize-to-llvm -reconcile-unrealized-casts | FileCheck %s

// Negative regression test: after scf-to-cf inside a warp_specialize partition,
// a join block argument can receive either capture 0 (%good, align 16) or
// capture 1 (%weak, align 1). Only the partition entry block maps arguments to
// explicit captures; join blocks must fall through to CFG predecessor checks so
// the store falls back to alignment-1 scalar i8 stores instead of emitting an
// invalid alignment-4 i32 store.
//
// CHECK-LABEL: llvm.func @ws_align
// CHECK: llvm.cond_br %arg0,
// CHECK-NOT: llvm.store {{.*}} : i32, !llvm.ptr<3>
// CHECK-NOT: llvm.store {{.*}} : i16, !llvm.ptr<3>
// CHECK: llvm.store {{.*}} {alignment = 1 : i64} : vector<1xi8>, !llvm.ptr<3>
// CHECK-NOT: llvm.store {{.*}} : i32, !llvm.ptr<3>
// CHECK-NOT: llvm.store {{.*}} : i16, !llvm.ptr<3>
// CHECK: llvm.return

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#pad = #ttg.padded_shared<[16:+1] {order = [0, 1], shape = [64, 16]}>
!buf = !ttg.memdesc<64x16xi8, #shared, #ttg.shared_memory, mutable>
!padbuf = !ttg.memdesc<64x16xi8, #pad, #ttg.shared_memory, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_align(%cond: i1) {
    %pad = ttg.local_alloc : () -> !padbuf
    %weak = ttg.local_alloc {alignment = 1 : i32} : () -> !buf
    %good = ttg.local_alloc {alignment = 16 : i32} : () -> !buf
    ttg.warp_specialize(%good, %weak, %cond, %pad)
    default {
      ttg.warp_yield
    }
    partition0(%a: !buf, %b: !buf, %c: i1, %p: !padbuf) num_warps(4) {
      %src = arith.constant dense<7> : tensor<64x16xi8, #mma>
      %dst = scf.if %c -> (!buf) {
        scf.yield %a : !buf
      } else {
        scf.yield %b : !buf
      }
      ttg.local_store %src, %dst : tensor<64x16xi8, #mma> -> !buf
      ttg.local_store %src, %p : tensor<64x16xi8, #mma> -> !padbuf
      ttg.warp_return
    } : (!buf, !buf, i1, !padbuf) -> ()
    tt.return
  }
}

// -----

// Positive regression test (PR #254 P1-2): when all incoming captures to a
// warp_specialize partition join block are 16B-aligned (%good0 and %good1),
// entry-block capture tracing proves alignment on both edges and emits
// butterfly-transposed alignment-4 i32 stores with zero scalar i8 stores.
//
// CHECK-LABEL: llvm.func @ws_align_positive
// CHECK: llvm.cond_br %arg0,
// CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
// CHECK: nvvm.shfl.sync  bfly
// CHECK: ppu.prmt.b32
// CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
// CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
// CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
// CHECK: llvm.return

#mma_pos = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_pos = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
!buf_pos = !ttg.memdesc<64x16xi8, #shared_pos, #ttg.shared_memory, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_align_positive(%cond: i1) {
    %good0 = ttg.local_alloc {alignment = 16 : i32} : () -> !buf_pos
    %good1 = ttg.local_alloc {alignment = 16 : i32} : () -> !buf_pos
    ttg.warp_specialize(%good0, %good1, %cond)
    default {
      ttg.warp_yield
    }
    partition0(%a: !buf_pos, %b: !buf_pos, %c: i1) num_warps(4) {
      %src = arith.constant dense<7> : tensor<64x16xi8, #mma_pos>
      %dst = scf.if %c -> (!buf_pos) {
        scf.yield %a : !buf_pos
      } else {
        scf.yield %b : !buf_pos
      }
      ttg.local_store %src, %dst : tensor<64x16xi8, #mma_pos> -> !buf_pos
      ttg.warp_return
    } : (!buf_pos, !buf_pos, i1) -> ()
    tt.return
  }
}
