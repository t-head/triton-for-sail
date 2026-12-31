// RUN: triton-opt %s -split-input-file -ppugpu-warp-specialization=num-stages=2 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @hybrid_outer_load_and_inner_tma
  // Outer non-TMA tt.load (e.g., masked Q in Decode) stays on the consumer
  // side while inner tt.descriptor_load (K) uses TMA producer commits.
  // CHECK: ttg.warp_specialize
  // CHECK: default {
  // CHECK: ttpg.async_tma_copy_global_to_local
  // CHECK: partition0(
  // CHECK: tt.load
  // CHECK: ttpg.warp_group_dot
  tt.func @hybrid_outer_load_and_inner_tma(
      %q_ptr: !tt.ptr<bf16>,
      %k_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %out: !tt.ptr<f32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c128 = arith.constant 128 : i32
    %q_ptrs = tt.splat %q_ptr : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>, #blocked>
    %q = tt.load %q_ptrs : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %q_mem = ttg.local_alloc %q : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %init = arith.constant dense<0.0> : tensor<64x128xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<64x128xf32, #mma> : i32 {
      %off_k = arith.muli %k, %c128 : i32
      %k_tile = tt.descriptor_load %k_desc[%off_k, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %k_mem = ttg.local_alloc %k_tile : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %k_t = ttg.memdesc_trans %k_mem {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared, #smem> -> !ttg.memdesc<128x128xbf16, #shared_t, #smem>
      %dot = ttpg.warp_group_dot %q_mem, %k_t, %acc {maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<64x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared_t, #smem> -> tensor<64x128xf32, #mma>
      scf.yield %dot : tensor<64x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %out_ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>, #mma>
    tt.store %out_ptrs, %result : tensor<64x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @paged_scalar_index_load_in_ws_loop
  // Scalar tt.load inside WS loop (e.g., page_table lookup) feeds TMA
  // descriptor coordinates in the producer without aborting warp specialization.
  // CHECK: ttg.warp_specialize
  // CHECK: default {
  // CHECK: tt.load
  // CHECK: ttpg.async_tma_copy_global_to_local
  // CHECK: partition0(
  // CHECK: ttpg.warp_group_dot
  tt.func @paged_scalar_index_load_in_ws_loop(
      %q_ptr: !tt.ptr<bf16>,
      %pt_ptr: !tt.ptr<i32>,
      %k_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %out: !tt.ptr<f32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c128 = arith.constant 128 : i32
    %q_ptrs = tt.splat %q_ptr : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>, #blocked>
    %q = tt.load %q_ptrs : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %q_mem = ttg.local_alloc %q : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %init = arith.constant dense<0.0> : tensor<64x128xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<64x128xf32, #mma> : i32 {
      %pt_elem = tt.addptr %pt_ptr, %k : !tt.ptr<i32>, i32
      %phys_page = tt.load %pt_elem : !tt.ptr<i32>
      %row_y = arith.muli %phys_page, %c128 : i32
      %k_tile = tt.descriptor_load %k_desc[%row_y, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %k_mem = ttg.local_alloc %k_tile : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %k_t = ttg.memdesc_trans %k_mem {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared, #smem> -> !ttg.memdesc<128x128xbf16, #shared_t, #smem>
      %dot = ttpg.warp_group_dot %q_mem, %k_t, %acc {maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<64x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared_t, #smem> -> tensor<64x128xf32, #mma>
      scf.yield %dot : tensor<64x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %out_ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>, #mma>
    tt.store %out_ptrs, %result : tensor<64x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensor_load_in_loop_fallback
  // Tensor tt.load inside WS loop still falls back to regular software pipeliner.
  // CHECK-NOT: ttg.warp_specialize
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot
  tt.func @tensor_load_in_loop_fallback(
      %q_ptr: !tt.ptr<bf16>,
      %k_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %out: !tt.ptr<f32>,
      %k_tiles: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c128 = arith.constant 128 : i32
    %q_ptrs = tt.splat %q_ptr : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>, #blocked>
    %init = arith.constant dense<0.0> : tensor<64x128xf32, #mma>
    %result = scf.for %k = %c0 to %k_tiles step %c1 iter_args(%acc = %init) -> tensor<64x128xf32, #mma> : i32 {
      %off_k = arith.muli %k, %c128 : i32
      %q = tt.load %q_ptrs : tensor<64x128x!tt.ptr<bf16>, #blocked>
      %q_mem = ttg.local_alloc %q : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
      %k_tile = tt.descriptor_load %k_desc[%off_k, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %k_mem = ttg.local_alloc %k_tile : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %k_t = ttg.memdesc_trans %k_mem {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared, #smem> -> !ttg.memdesc<128x128xbf16, #shared_t, #smem>
      %dot = ttpg.warp_group_dot %q_mem, %k_t, %acc {maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<64x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared_t, #smem> -> tensor<64x128xf32, #mma>
      scf.yield %dot : tensor<64x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %out_ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>, #mma>
    tt.store %out_ptrs, %result : tensor<64x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}
