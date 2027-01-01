// RUN: triton-opt %s -split-input-file -ppugpu-warp-specialization=num-stages=2 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

// Tests that two sequential warp-specialized loops sharing a top-level TMA
// producer (Q) and chaining consumer loop results via iter_args do not crash
// with UAF or spurious non-TMA channels.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @two_sequential_loops_shared_q
  // CHECK: ttg.warp_specialize
  // CHECK: partition0(
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot
  // CHECK: partition1(
  // CHECK: scf.for
  // CHECK: scf.for
  tt.func @two_sequential_loops_shared_q(
      %q_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %k_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %out: !tt.ptr<f32>,
      %mid: i32,
      %hi: i32) {
    %c0 = arith.constant 0 : i32
    %c128 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #mma>
    %q = tt.descriptor_load %q_desc[%c0, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
    %q_mem = ttg.local_alloc %q : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
    %acc1 = scf.for %iv = %c0 to %mid step %c128 iter_args(%acc = %zero) -> tensor<128x128xf32, #mma> : i32 {
      %k = tt.descriptor_load %k_desc[%iv, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %k_mem = ttg.local_alloc %k : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %d = ttpg.warp_group_dot %q_mem, %k_mem, %acc : !ttg.memdesc<128x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %acc2 = scf.for %iv = %mid to %hi step %c128 iter_args(%acc = %acc1) -> tensor<128x128xf32, #mma> : i32 {
      %k = tt.descriptor_load %k_desc[%iv, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %k_mem = ttg.local_alloc %k : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %d = ttpg.warp_group_dot %q_mem, %k_mem, %acc : !ttg.memdesc<128x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %acc2 : tensor<128x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

// Negative test: scf.if with else block containing a channel load must NOT be warp-specialized.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @channel_in_else_skipped
  // CHECK-NOT: ttg.warp_specialize
  // CHECK: scf.for
  tt.func @channel_in_else_skipped(
      %a_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %b_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %out: !tt.ptr<f32>,
      %n_ctx: i32,
      %cond: i1) {
    %c0 = arith.constant 0 : i32
    %c128 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #mma>
    %a = tt.descriptor_load %a_desc[%c0, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
    %a_mem = ttg.local_alloc %a : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
    %res = scf.for %iv = %c0 to %n_ctx step %c128 iter_args(%acc = %zero) -> tensor<128x128xf32, #mma> : i32 {
      %b = scf.if %cond -> (tensor<128x128xbf16, #blocked>) {
        %b1 = tt.descriptor_load %b_desc[%iv, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
        scf.yield %b1 : tensor<128x128xbf16, #blocked>
      } else {
        %b2 = tt.descriptor_load %b_desc[%c0, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
        scf.yield %b2 : tensor<128x128xbf16, #blocked>
      }
      %b_mem = ttg.local_alloc %b : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %dot = ttpg.warp_group_dot %a_mem, %b_mem, %acc : !ttg.memdesc<128x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
      scf.yield %dot : tensor<128x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %res : tensor<128x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}
