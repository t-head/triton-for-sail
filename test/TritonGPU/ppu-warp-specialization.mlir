// RUN: triton-opt %s -ppugpu-warp-specialization=num-stages=3 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @scaled_dot_single_consumer
  // CHECK: ttg.warp_specialize
  // CHECK-NOT: partition1
  // CHECK: ttpg.warp_group_dot_scaled
  // CHECK-NOT: ttpg.warp_group_dot_scaled
  tt.func @scaled_dot_single_consumer(
      %a_desc: !tt.tensordesc<tensor<128x64xf8E4M3FN>>,
      %b_desc: !tt.tensordesc<tensor<64x256xf8E4M3FN>>,
      %c_desc: !tt.tensordesc<tensor<128x256xf32>>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %init = arith.constant dense<0.0> : tensor<128x256xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<128x256xf32, #mma> : i32 {
      %off_k = arith.muli %k, %c64 : i32
      %a = tt.descriptor_load %a_desc[%c0, %off_k] : !tt.tensordesc<tensor<128x64xf8E4M3FN>> -> tensor<128x64xf8E4M3FN, #blocked>
      %a_mem = ttg.local_alloc %a : (tensor<128x64xf8E4M3FN, #blocked>) -> !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem>
      %b = tt.descriptor_load %b_desc[%off_k, %c0] : !tt.tensordesc<tensor<64x256xf8E4M3FN>> -> tensor<64x256xf8E4M3FN, #blocked>
      %b_mem = ttg.local_alloc %b : (tensor<64x256xf8E4M3FN, #blocked>) -> !ttg.memdesc<64x256xf8E4M3FN, #shared, #smem>
      %a_scale = arith.constant dense<127> : tensor<128x1xi8, #blocked>
      %b_scale = arith.constant dense<127> : tensor<256x1xi8, #blocked>
      %dot = ttpg.warp_group_dot_scaled %a_mem scale %a_scale, %b_mem scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem> * !ttg.memdesc<64x256xf8E4M3FN, #shared, #smem> -> tensor<128x256xf32, #mma>, tensor<128x1xi8, #blocked>, tensor<256x1xi8, #blocked>
      scf.yield %dot : tensor<128x256xf32, #mma>
    } {tt.num_stages = 3 : i32, tt.warp_specialize}
    tt.descriptor_store %c_desc[%c0, %c0], %result : !tt.tensordesc<tensor<128x256xf32>>, tensor<128x256xf32, #mma>
    tt.return
  }

  // CHECK-LABEL: @ordinary_dot_multiple_consumers
  tt.func @ordinary_dot_multiple_consumers(
      %a_desc: !tt.tensordesc<tensor<128x64xf8E4M3FN>>,
      %b_desc: !tt.tensordesc<tensor<64x256xf8E4M3FN>>,
      %out: !tt.ptr<f32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %init = arith.constant dense<0.0> : tensor<128x256xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<128x256xf32, #mma> : i32 {
      %off_k = arith.muli %k, %c64 : i32
      %a = tt.descriptor_load %a_desc[%c0, %off_k] : !tt.tensordesc<tensor<128x64xf8E4M3FN>> -> tensor<128x64xf8E4M3FN, #blocked>
      %a_mem = ttg.local_alloc %a : (tensor<128x64xf8E4M3FN, #blocked>) -> !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem>
      %b = tt.descriptor_load %b_desc[%off_k, %c0] : !tt.tensordesc<tensor<64x256xf8E4M3FN>> -> tensor<64x256xf8E4M3FN, #blocked>
      %b_mem = ttg.local_alloc %b : (tensor<64x256xf8E4M3FN, #blocked>) -> !ttg.memdesc<64x256xf8E4M3FN, #shared, #smem>
      %dot = ttpg.warp_group_dot %a_mem, %b_mem, %acc {maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem> * !ttg.memdesc<64x256xf8E4M3FN, #shared, #smem> -> tensor<128x256xf32, #mma>
      scf.yield %dot : tensor<128x256xf32, #mma>
    } {tt.num_stages = 3 : i32, tt.warp_specialize}
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<128x256x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %result : tensor<128x256x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// CHECK: ttg.warp_specialize
// CHECK: partition0(
// CHECK: ttpg.warp_group_dot
// CHECK: partition1(
// CHECK: ttpg.warp_group_dot
// CHECK-NOT: partition2
