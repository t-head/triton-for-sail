// RUN: triton-opt %s -split-input-file -tritongpu-pipeline | FileCheck %s

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: scaled_only
  tt.func @scaled_only(
      %a: !ttg.memdesc<64x32xf8E4M3FN, #shared, #smem>,
      %b: !ttg.memdesc<32x64xf8E4M3FN, #shared, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>) -> tensor<64x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> tensor<64x64xf32, #mma> : i32 {
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
      %dot = ttpg.warp_group_dot_scaled %a scale %a_scale, %b scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared, #smem> -> tensor<64x64xf32, #mma>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      scf.yield %dot : tensor<64x64xf32, #mma>
    }
    // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
    tt.return %result : tensor<64x64xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#mma_scaled = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#shared_f16 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared_f8 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: mixed_dots
  tt.func @mixed_dots(
      %a: tensor<64x32xf16, #dot_a>,
      %b: !ttg.memdesc<32x64xf16, #shared_f16, #smem>,
      %scaled_a: !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem>,
      %scaled_b: !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>) -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %scaled_init = arith.constant dense<0.0> : tensor<64x64xf32, #mma_scaled>
    %result:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init, %scaled_acc = %scaled_init) -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>) : i32 {
      // CHECK-COUNT-2: ttpg.warp_group_dot {{.*}} {isAsync = true
      %dot = ttpg.warp_group_dot %a, %b, %acc {isAsync = false} : tensor<64x32xf16, #dot_a> * !ttg.memdesc<32x64xf16, #shared_f16, #smem> -> tensor<64x64xf32, #mma>
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 3 : i32}
      %scaled_dot = ttpg.warp_group_dot_scaled %scaled_a scale %a_scale, %scaled_b scale %b_scale, %scaled_acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem> -> tensor<64x64xf32, #mma_scaled>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      scf.yield %dot, %scaled_dot : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>
    }
    // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
    tt.return %result#0, %result#1 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>
  }
}
