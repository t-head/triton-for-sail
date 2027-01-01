// RUN: triton-opt %s -split-input-file -tritonppugpu-accelerate-matmul | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 2], order = [1, 0]}>

// When M=64 < 16*numWarps (numWarps=8), chained dots must NOT force
// warpsPerCTA = [8, 1] (which aliases both warp groups onto the same 64 rows
// and duplicates QK compute). It should partition as [4, 2].
// CHECK: #mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 32, 16], vecSize = 2}>
// CHECK: #mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 256, 16], vecSize = 2}>
// CHECK-LABEL: @chained_dot_m64_nw8
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @chained_dot_m64_nw8(
      %q: tensor<64x512xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %k: tensor<512x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %v: tensor<64x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %out: !tt.ptr<f32>) {
    %c0 = arith.constant dense<0.0> : tensor<64x64xf32, #blocked>
    %c1 = arith.constant dense<0.0> : tensor<64x512xf32, #blocked>
    %qk = tt.dot %q, %k, %c0 : tensor<64x512xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<512x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %p_bf = arith.truncf %qk : tensor<64x64xf32, #blocked> to tensor<64x64xbf16, #blocked>
    %p = ttg.convert_layout %p_bf : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %o = tt.dot %p, %v, %c1 : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x512xf32, #blocked>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x512x!tt.ptr<f32>, #blocked>
    tt.store %ptrs, %o : tensor<64x512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>

// Control: when M=128 >= 16*numWarps (numWarps=8), chained dots keep
// warpsPerCTA = [8, 1] so reductions stay warp-local (FlashAttention Prefill).
// CHECK: #mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16], vecSize = 2}>
// CHECK-LABEL: @chained_dot_m128_nw8
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @chained_dot_m128_nw8(
      %q: tensor<128x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %k: tensor<128x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %v: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %out: !tt.ptr<f32>) {
    %c0 = arith.constant dense<0.0> : tensor<128x64xf32, #blocked>
    %c1 = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %qk = tt.dot %q, %k, %c0 : tensor<128x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x64xf32, #blocked>
    %p_bf = arith.truncf %qk : tensor<128x64xf32, #blocked> to tensor<128x64xbf16, #blocked>
    %p = ttg.convert_layout %p_bf : tensor<128x64xbf16, #blocked> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %o = tt.dot %p, %v, %c1 : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #blocked>
    tt.store %ptrs, %o : tensor<128x128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
