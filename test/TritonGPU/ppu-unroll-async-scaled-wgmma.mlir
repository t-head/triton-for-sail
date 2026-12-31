// RUN: triton-opt %s -split-input-file -triton-ppu-gpu-fence-insertion=compute-capability=90 | FileCheck %s

#mma_1x1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [32, 128, 32]}>
#mma_1x2 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [32, 64, 32]}>
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @unroll_1x1_async_scaled_wgmma_in_ws
  // CHECK: partition0(
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  tt.func @unroll_1x1_async_scaled_wgmma_in_ws(
      %a: !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>,
      %b: !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>,
      %ub: i32) {
    ttg.warp_specialize(%a, %b, %ub)
    default {
      ttg.warp_yield
    }
    partition0(%pa: !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>, %pb: !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>, %pub: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %sa = arith.constant dense<127> : tensor<128x4xi8, #blocked>
      %sb = arith.constant dense<127> : tensor<128x4xi8, #blocked>
      %init = arith.constant dense<0.0> : tensor<128x128xf32, #mma_1x1>
      %res = scf.for %k = %c0 to %pub step %c1 iter_args(%acc = %init) -> tensor<128x128xf32, #mma_1x1> : i32 {
        %d = ttpg.warp_group_dot_scaled %pa scale %sa, %pb scale %sb, %acc, lhs = e4m3 rhs = e4m3 {isAsync = true} : !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem> * !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem> -> tensor<128x128xf32, #mma_1x1>, tensor<128x4xi8, #blocked>, tensor<128x4xi8, #blocked>
        %w = ttpg.warp_group_dot_wait %d {pendings = 1 : i32} : tensor<128x128xf32, #mma_1x1>
        scf.yield %w : tensor<128x128xf32, #mma_1x1>
      }
      ttg.warp_return
    } : (!ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>, !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>, i32) -> ()
    tt.return
  }

  // Negative control 1: numRepN == 2 (128 != 64) inside WS must NOT be 2-unrolled.
  // CHECK-LABEL: tt.func @skip_unroll_when_num_rep_n_gt_1
  // CHECK: partition0(
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK-NOT: ttpg.warp_group_dot_scaled
  tt.func @skip_unroll_when_num_rep_n_gt_1(
      %a: !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>,
      %b: !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>,
      %ub: i32) {
    ttg.warp_specialize(%a, %b, %ub)
    default {
      ttg.warp_yield
    }
    partition0(%pa: !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>, %pb: !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>, %pub: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %sa = arith.constant dense<127> : tensor<128x4xi8, #blocked>
      %sb = arith.constant dense<127> : tensor<128x4xi8, #blocked>
      %init = arith.constant dense<0.0> : tensor<128x128xf32, #mma_1x2>
      %res = scf.for %k = %c0 to %pub step %c1 iter_args(%acc = %init) -> tensor<128x128xf32, #mma_1x2> : i32 {
        %d = ttpg.warp_group_dot_scaled %pa scale %sa, %pb scale %sb, %acc, lhs = e4m3 rhs = e4m3 {isAsync = true} : !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem> * !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem> -> tensor<128x128xf32, #mma_1x2>, tensor<128x4xi8, #blocked>, tensor<128x4xi8, #blocked>
        %w = ttpg.warp_group_dot_wait %d {pendings = 1 : i32} : tensor<128x128xf32, #mma_1x2>
        scf.yield %w : tensor<128x128xf32, #mma_1x2>
      }
      ttg.warp_return
    } : (!ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>, !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>, i32) -> ()
    tt.return
  }

  // Negative control 2: non-WS loop must NOT be 2-unrolled.
  // CHECK-LABEL: tt.func @skip_unroll_outside_ws
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK-NOT: ttpg.warp_group_dot_scaled
  tt.func @skip_unroll_outside_ws(
      %a: !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem>,
      %b: !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem>,
      %sa: tensor<128x4xi8, #blocked>,
      %sb: tensor<128x4xi8, #blocked>,
      %ub: i32) -> tensor<128x128xf32, #mma_1x1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %init = arith.constant dense<0.0> : tensor<128x128xf32, #mma_1x1>
    %res = scf.for %k = %c0 to %ub step %c1 iter_args(%acc = %init) -> tensor<128x128xf32, #mma_1x1> : i32 {
      %d = ttpg.warp_group_dot_scaled %a scale %sa, %b scale %sb, %acc, lhs = e4m3 rhs = e4m3 {isAsync = true} : !ttg.memdesc<128x128xf8E4M3FN, #shared_a, #smem> * !ttg.memdesc<128x128xf8E4M3FN, #shared_b, #smem> -> tensor<128x128xf32, #mma_1x1>, tensor<128x4xi8, #blocked>, tensor<128x4xi8, #blocked>
      %w = ttpg.warp_group_dot_wait %d {pendings = 1 : i32} : tensor<128x128xf32, #mma_1x1>
      scf.yield %w : tensor<128x128xf32, #mma_1x1>
    }
    tt.return %res : tensor<128x128xf32, #mma_1x1>
  }
}
