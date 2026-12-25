// RUN: triton-opt %s -split-input-file --ppugpu-test-ws-data-partition=num-warp-groups=3 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @descriptor_load_block_arg_coordinates
  // CHECK-SAME: %[[X:arg[0-9]+]]: i32)
  tt.func public @descriptor_load_block_arg_coordinates(
      %a0_ptr: !tt.ptr<i8>, %a1_ptr: !tt.ptr<i8>, %b_ptr: !tt.ptr<i8>,
      %out: !tt.ptr<bf16>, %x: i32) {
    %cst = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %a0_desc = ttpg.reinterpret_tensor_descriptor %a0_ptr {async_task_id = array<i32: 0>} : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared>
    %a1_desc = ttpg.reinterpret_tensor_descriptor %a1_ptr {async_task_id = array<i32: 0>} : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared>
    %b_desc = ttpg.reinterpret_tensor_descriptor %b_ptr {async_task_id = array<i32: 0>} : !tt.ptr<i8> to !tt.tensordesc<64x128xbf16, #shared>
    // CHECK: tt.descriptor_load %{{.*}}[%[[X]], %[[X]]] {{.*}} -> tensor<64x64xbf16
    // CHECK: %[[A0_OFFSET:.*]] = arith.addi %[[X]],
    // CHECK: tt.descriptor_load %{{.*}}[%[[A0_OFFSET]], %[[X]]] {{.*}} -> tensor<64x64xbf16
    %a0 = tt.descriptor_load %a0_desc[%x, %x] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
    // CHECK: tt.descriptor_load %{{.*}}[%[[X]], %[[X]]] {{.*}} -> tensor<64x64xbf16
    // CHECK: %[[A1_OFFSET:.*]] = arith.addi %[[X]],
    // CHECK: tt.descriptor_load %{{.*}}[%[[A1_OFFSET]], %[[X]]] {{.*}} -> tensor<64x64xbf16
    %a1 = tt.descriptor_load %a1_desc[%x, %x] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
    %sum = arith.addf %a0, %a1 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #blocked>
    %a = ttg.local_alloc %sum {async_task_id = array<i32: 1, 2>} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
    %b_value = tt.descriptor_load %b_desc[%x, %x] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x128xbf16, #shared> -> tensor<64x128xbf16, #blocked>
    %b = ttg.local_alloc %b_value {async_task_id = array<i32: 1, 2>} : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %dot = ttpg.warp_group_dot %a, %b, %cst {async_task_id = array<i32: 1, 2>} : !ttg.memdesc<128x64xbf16, #shared, #smem> * !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
    %result = arith.truncf %dot {async_task_id = array<i32: 1, 2>} : tensor<128x128xf32, #mma> to tensor<128x128xbf16, #mma>
    %ptrs = tt.splat %out {async_task_id = array<i32: 1, 2>} : !tt.ptr<bf16> -> tensor<128x128x!tt.ptr<bf16>, #mma>
    tt.store %ptrs, %result {async_task_id = array<i32: 1, 2>} : tensor<128x128x!tt.ptr<bf16>, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @descriptor_store_block_arg_coordinates
  // CHECK-SAME: %[[X:arg[0-9]+]]: i32)
  tt.func public @descriptor_store_block_arg_coordinates(
      %a_ptr: !tt.ptr<i8>, %b_ptr: !tt.ptr<i8>,
      %out0_ptr: !tt.ptr<i8>, %out1_ptr: !tt.ptr<i8>, %x: i32) {
    %cst = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %zero = arith.constant {async_task_id = array<i32: 0>} 0 : i32
    %a_desc = ttpg.reinterpret_tensor_descriptor %a_ptr {async_task_id = array<i32: 0>} : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared>
    %b_desc = ttpg.reinterpret_tensor_descriptor %b_ptr {async_task_id = array<i32: 0>} : !tt.ptr<i8> to !tt.tensordesc<64x128xbf16, #shared>
    %out0 = ttpg.reinterpret_tensor_descriptor %out0_ptr {async_task_id = array<i32: 1, 2>} : !tt.ptr<i8> to !tt.tensordesc<128x128xbf16, #shared>
    %out1 = ttpg.reinterpret_tensor_descriptor %out1_ptr {async_task_id = array<i32: 1, 2>} : !tt.ptr<i8> to !tt.tensordesc<128x128xbf16, #shared>
    %a_value = tt.descriptor_load %a_desc[%zero, %zero] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
    %b_value = tt.descriptor_load %b_desc[%zero, %zero] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x128xbf16, #shared> -> tensor<64x128xbf16, #blocked>
    %a = ttg.local_alloc %a_value {async_task_id = array<i32: 1, 2>} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
    %b = ttg.local_alloc %b_value {async_task_id = array<i32: 1, 2>} : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %dot = ttpg.warp_group_dot %a, %b, %cst {async_task_id = array<i32: 1, 2>} : !ttg.memdesc<128x64xbf16, #shared, #smem> * !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
    %result = arith.truncf %dot {async_task_id = array<i32: 1, 2>} : tensor<128x128xf32, #mma> to tensor<128x128xbf16, #mma>
    // CHECK: tt.descriptor_store %{{.*}}[%[[X]], %[[X]]], %{{.*}} : {{.*}} tensor<64x128xbf16
    // CHECK: %[[OUT0_OFFSET:.*]] = arith.addi %[[X]],
    // CHECK: tt.descriptor_store %{{.*}}[%[[OUT0_OFFSET]], %[[X]]], %{{.*}} : {{.*}} tensor<64x128xbf16
    // CHECK: tt.descriptor_store %{{.*}}[%[[X]], %[[X]]], %{{.*}} : {{.*}} tensor<64x128xbf16
    // CHECK: %[[OUT1_OFFSET:.*]] = arith.addi %[[X]],
    // CHECK: tt.descriptor_store %{{.*}}[%[[OUT1_OFFSET]], %[[X]]], %{{.*}} : {{.*}} tensor<64x128xbf16
    tt.descriptor_store %out0[%x, %x], %result {async_task_id = array<i32: 1, 2>} : !tt.tensordesc<128x128xbf16, #shared>, tensor<128x128xbf16, #mma>
    tt.descriptor_store %out1[%x, %x], %result {async_task_id = array<i32: 1, 2>} : !tt.tensordesc<128x128xbf16, #shared>, tensor<128x128xbf16, #mma>
    tt.return
  }
}
