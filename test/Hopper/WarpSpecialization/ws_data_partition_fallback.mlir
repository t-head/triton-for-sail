// RUN: not triton-opt %s --nvgpu-test-ws-data-partition=num-warp-groups=3 -o /dev/null

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @non_atomic_chained_dot_output_fallback(
      %a0_value: tensor<128x64xbf16, #blocked>,
      %b0_value: tensor<64x128xbf16, #blocked>,
      %a1_value: tensor<128x128xbf16, #blocked>, %out: !tt.ptr<bf16>) {
    %cst = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %a0 = ttg.local_alloc %a0_value {async_task_id = array<i32: 1, 2>} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
    %b0 = ttg.local_alloc %b0_value {async_task_id = array<i32: 1, 2>} : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %dot0 = ttng.warp_group_dot %a0, %b0, %cst {async_task_id = array<i32: 1, 2>, inputPrecision = 0 : i32} : !ttg.memdesc<128x64xbf16, #shared, #smem> * !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
    %dot0_bf16 = arith.truncf %dot0 {async_task_id = array<i32: 1, 2>} : tensor<128x128xf32, #mma> to tensor<128x128xbf16, #mma>
    %b1 = ttg.local_alloc %dot0_bf16 {async_task_id = array<i32: 1, 2>} : (tensor<128x128xbf16, #mma>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
    %a1 = ttg.local_alloc %a1_value {async_task_id = array<i32: 1, 2>} : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
    %dot1 = ttng.warp_group_dot %a1, %b1, %cst {async_task_id = array<i32: 1, 2>, inputPrecision = 0 : i32} : !ttg.memdesc<128x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
    %result = arith.truncf %dot1 {async_task_id = array<i32: 1, 2>} : tensor<128x128xf32, #mma> to tensor<128x128xbf16, #mma>
    %ptrs = tt.splat %out {async_task_id = array<i32: 1, 2>} : !tt.ptr<bf16> -> tensor<128x128x!tt.ptr<bf16>, #mma>
    tt.store %ptrs, %result {async_task_id = array<i32: 1, 2>} : tensor<128x128x!tt.ptr<bf16>, #mma>
    tt.return
  }
}
