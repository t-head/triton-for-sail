// RUN: triton-opt %s -ppugpu-warp-specialization=num-stages=3 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @scaled_dot_single_consumer
  // CHECK: ttg.warp_specialize
  // CHECK-NOT: partition1
  // CHECK: ttpg.async_tma_copy_global_to_local
  // CHECK-NOT: {multicast}
  // CHECK: ttpg.warp_group_dot_scaled
  // CHECK-NOT: ttpg.warp_group_dot_scaled
  tt.func @scaled_dot_single_consumer(
      %a_desc: !tt.tensordesc<128x64xf8E4M3FN, #shared>,
      %b_desc: !tt.tensordesc<64x256xf8E4M3FN, #shared_b>,
      %c_desc: !tt.tensordesc<128x256xf32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %init = arith.constant dense<0.0> : tensor<128x256xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<128x256xf32, #mma> : i32 {
      %off_k = arith.muli %k, %c64 : i32
      %a = tt.descriptor_load %a_desc[%c0, %off_k] : !tt.tensordesc<128x64xf8E4M3FN, #shared> -> tensor<128x64xf8E4M3FN, #blocked>
      %a_mem = ttg.local_alloc %a : (tensor<128x64xf8E4M3FN, #blocked>) -> !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem>
      %b = tt.descriptor_load %b_desc[%off_k, %c0] : !tt.tensordesc<64x256xf8E4M3FN, #shared_b> -> tensor<64x256xf8E4M3FN, #blocked>
      %b_mem = ttg.local_alloc %b : (tensor<64x256xf8E4M3FN, #blocked>) -> !ttg.memdesc<64x256xf8E4M3FN, #shared_b, #smem>
      %a_scale = arith.constant dense<127> : tensor<128x1xi8, #blocked>
      %b_scale = arith.constant dense<127> : tensor<256x1xi8, #blocked>
      %dot = ttpg.warp_group_dot_scaled %a_mem scale %a_scale, %b_mem scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem> * !ttg.memdesc<64x256xf8E4M3FN, #shared_b, #smem> -> tensor<128x256xf32, #mma>, tensor<128x1xi8, #blocked>, tensor<256x1xi8, #blocked>
      scf.yield %dot : tensor<128x256xf32, #mma>
    } {tt.num_stages = 3 : i32, tt.warp_specialize}
    tt.descriptor_store %c_desc[%c0, %c0], %result : !tt.tensordesc<128x256xf32>, tensor<128x256xf32, #mma>
    tt.return
  }

  // CHECK-LABEL: @ordinary_dot_multiple_consumers
  tt.func @ordinary_dot_multiple_consumers(
      %b_desc: !tt.tensordesc<64x256xf8E4M3FN, #shared_b>,
      %out: !tt.ptr<f32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %init = arith.constant dense<0.0> : tensor<128x256xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<128x256xf32, #mma> : i32 {
      %off_k = arith.muli %k, %c64 : i32
      %a = arith.constant dense<0.0> : tensor<128x64xf8E4M3FN, #blocked>
      %a_mem = ttg.local_alloc %a : (tensor<128x64xf8E4M3FN, #blocked>) -> !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem>
      %b = tt.descriptor_load %b_desc[%off_k, %c0] : !tt.tensordesc<64x256xf8E4M3FN, #shared_b> -> tensor<64x256xf8E4M3FN, #blocked>
      %b_mem = ttg.local_alloc %b : (tensor<64x256xf8E4M3FN, #blocked>) -> !ttg.memdesc<64x256xf8E4M3FN, #shared_b, #smem>
      %dot = ttpg.warp_group_dot %a_mem, %b_mem, %acc {maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<128x64xf8E4M3FN, #shared, #smem> * !ttg.memdesc<64x256xf8E4M3FN, #shared_b, #smem> -> tensor<128x256xf32, #mma>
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

#blocked_multi = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[1, 0]]}>
#mma_multi = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], CGALayout = [[1, 0]]}>
#shared_multi = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8, CGALayout = [[1, 0]]}>
#shared_b_multi = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, CGALayout = [[1, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @multi_cta_warp_specialize
  // CHECK: ttpg.fence_async_shared {bCluster = true}
  // CHECK: ttpg.cluster_barrier
  // CHECK: ttg.warp_specialize
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}}pendings = 1 : i32, warpGroupLocal
  // CHECK: ttpg.arrive_barrier {{.*}}ppu.cluster_arrive = 2 : i32
  // CHECK: ttpg.warp_group_dot_wait {{.*}}pendings = 0 : i32, warpGroupLocal
  // CHECK: ttpg.cluster_barrier
  tt.func @multi_cta_warp_specialize(
      %a_desc: !tt.tensordesc<128x64xf8E4M3FN, #shared_multi>,
      %b_desc: !tt.tensordesc<64x256xf8E4M3FN, #shared_b_multi>,
      %c_desc: !tt.tensordesc<128x256xf32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %init = arith.constant dense<0.0> : tensor<128x256xf32, #mma_multi>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<128x256xf32, #mma_multi> : i32 {
      %off_k = arith.muli %k, %c64 : i32
      %a = tt.descriptor_load %a_desc[%c0, %off_k] : !tt.tensordesc<128x64xf8E4M3FN, #shared_multi> -> tensor<128x64xf8E4M3FN, #blocked_multi>
      %a_mem = ttg.local_alloc %a : (tensor<128x64xf8E4M3FN, #blocked_multi>) -> !ttg.memdesc<128x64xf8E4M3FN, #shared_multi, #smem>
      %b = tt.descriptor_load %b_desc[%off_k, %c0] : !tt.tensordesc<64x256xf8E4M3FN, #shared_b_multi> -> tensor<64x256xf8E4M3FN, #blocked_multi>
      %b_mem = ttg.local_alloc %b : (tensor<64x256xf8E4M3FN, #blocked_multi>) -> !ttg.memdesc<64x256xf8E4M3FN, #shared_b_multi, #smem>
      %dot = ttpg.warp_group_dot %a_mem, %b_mem, %acc {maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<128x64xf8E4M3FN, #shared_multi, #smem> * !ttg.memdesc<64x256xf8E4M3FN, #shared_b_multi, #smem> -> tensor<128x256xf32, #mma_multi>
      scf.yield %dot : tensor<128x256xf32, #mma_multi>
    } {tt.num_stages = 3 : i32, tt.warp_specialize}
    tt.descriptor_store %c_desc[%c0, %c0], %result : !tt.tensordesc<128x256xf32>, tensor<128x256xf32, #mma_multi>
    tt.return
  }
}

#blocked_s3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_256 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared_a256 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#shared_b256 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @scaled_dot_multiple_consumers_async
  // CHECK: ttg.warp_specialize
  // CHECK: partition0(
  // CHECK: tt.load
  // CHECK: ttpg.wait_barrier
  // CHECK: ttpg.warp_group_dot_scaled {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}}pendings = 1 : i32, warpGroupLocal
  // CHECK: partition1(
  // CHECK: ttpg.warp_group_dot_scaled {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}}pendings = 1 : i32, warpGroupLocal
  tt.func @scaled_dot_multiple_consumers_async(
      %a_ptr: !tt.ptr<f8E4M3FN>,
      %b_ptr: !tt.ptr<f8E4M3FN>,
      %as_ptr: !tt.ptr<i8>,
      %bs_ptr: !tt.ptr<i8>,
      %out: !tt.ptr<f32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c128 = arith.constant 128 : i32
    %c256 = arith.constant 256 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%c256, %c128], [%c128_i64, %c1_i64] : <f8E4M3FN>, <256x128xf8E4M3FN, #shared_a256>
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%c128, %c256], [%c128_i64, %c1_i64] : <f8E4M3FN>, <128x256xf8E4M3FN, #shared_b256>
    %init = arith.constant dense<0.0> : tensor<256x256xf32, #mma_256>
    %as_ptrs = tt.splat %as_ptr : !tt.ptr<i8> -> tensor<256x4x!tt.ptr<i8>, #blocked_s3>
    %bs_ptrs = tt.splat %bs_ptr : !tt.ptr<i8> -> tensor<256x4x!tt.ptr<i8>, #blocked_s3>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<256x256xf32, #mma_256> : i32 {
      %off_k = arith.muli %k, %c128 : i32
      %a = tt.descriptor_load %a_desc[%c0, %off_k] : !tt.tensordesc<256x128xf8E4M3FN, #shared_a256> -> tensor<256x128xf8E4M3FN, #blocked>
      %a_mem = ttg.local_alloc %a : (tensor<256x128xf8E4M3FN, #blocked>) -> !ttg.memdesc<256x128xf8E4M3FN, #shared_a256, #smem>
      %b = tt.descriptor_load %b_desc[%off_k, %c0] : !tt.tensordesc<128x256xf8E4M3FN, #shared_b256> -> tensor<128x256xf8E4M3FN, #blocked>
      %b_mem = ttg.local_alloc %b : (tensor<128x256xf8E4M3FN, #blocked>) -> !ttg.memdesc<128x256xf8E4M3FN, #shared_b256, #smem>
      %a_scale = tt.load %as_ptrs : tensor<256x4x!tt.ptr<i8>, #blocked_s3>
      %b_scale = tt.load %bs_ptrs : tensor<256x4x!tt.ptr<i8>, #blocked_s3>
      %dot = ttpg.warp_group_dot_scaled %a_mem scale %a_scale, %b_mem scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<256x128xf8E4M3FN, #shared_a256, #smem> * !ttg.memdesc<128x256xf8E4M3FN, #shared_b256, #smem> -> tensor<256x256xf32, #mma_256>, tensor<256x4xi8, #blocked_s3>, tensor<256x4xi8, #blocked_s3>
      scf.yield %dot : tensor<256x256xf32, #mma_256>
    } {tt.num_stages = 3 : i32, tt.warp_specialize}
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<256x256x!tt.ptr<f32>, #mma_256>
    tt.store %ptrs, %result : tensor<256x256x!tt.ptr<f32>, #mma_256>
    tt.return
  }
}
