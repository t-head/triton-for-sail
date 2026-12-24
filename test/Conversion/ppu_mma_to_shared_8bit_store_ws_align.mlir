// RUN: triton-opt %s --tritongpu-allocate-warp-groups --convert-scf-to-cf -allocate-shared-memory-ppu=compute-capability=90 -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -canonicalize -cse -convert-ppu-gpu-to-llvm -convert-warp-specialize-to-llvm -reconcile-unrealized-casts | FileCheck %s

// Regression test: after scf-to-cf inside a warp_specialize partition, a join
// block argument can receive either capture 0 (%good, align 16) or capture 1
// (%weak, align 1). Only the partition entry block maps arguments to explicit
// captures; join blocks must fall through to CFG predecessor checks so the
// store falls back to alignment-1 scalar i8 stores instead of emitting an
// invalid alignment-4 i32 store.
//
// CHECK-LABEL: llvm.func @ws_align
// CHECK: llvm.cond_br %arg0,
// CHECK-NOT: llvm.store {{.*}} : i32, !llvm.ptr<3>
// CHECK-NOT: llvm.store {{.*}} : i16, !llvm.ptr<3>
// CHECK: llvm.store {{.*}} {alignment = 1 : i64} : vector<1xi8>, !llvm.ptr<3>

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
