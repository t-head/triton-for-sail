// RUN: triton-opt %s -split-input-file -tritonppugpu-accelerate-matmul | FileCheck %s

// Verify that packed MXFP4 (e2m1, stored as i8) selects native m64n256
// WGMMAv4 (instrShape = [16, 256, 32]) on PPU0017 instead of falling into
// the int8 validN list (capped at 224 -> 2x m64n128 split).

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: #mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 32]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @mxfp4_wgmma_n256_native
  // CHECK: ttpg.warp_group_dot_scaled
  // CHECK-SAME: -> tensor<64x256xf32, #mma>
  tt.func public @mxfp4_wgmma_n256_native(
      %a: tensor<64x128xi8, #blocked_a>, %a_scale: tensor<64x8xi8, #scale>,
      %b: tensor<128x256xi8, #blocked>, %b_scale: tensor<256x8xi8, #scale>,
      %acc: tensor<64x256xf32, #blocked>) -> tensor<64x256xf32, #blocked> {
    %0 = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %acc
      lhs = e2m1 rhs = e2m1 {fastMath = false}
      : tensor<64x128xi8, #blocked_a>, tensor<64x8xi8, #scale>
      * tensor<128x256xi8, #blocked>, tensor<256x8xi8, #scale>
      -> tensor<64x256xf32, #blocked>
    tt.return %0 : tensor<64x256xf32, #blocked>
  }
}

// -----

// Verify 2-WG (8 warps, 128x256) MXFP4 scaled dot also selects native m64n256.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 4], order = [1, 0]}>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 2], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK: #mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 256, 32]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @mxfp4_wgmma_n256_2wg
  // CHECK: ttpg.warp_group_dot_scaled
  // CHECK-SAME: -> tensor<128x256xf32, #mma>
  tt.func public @mxfp4_wgmma_n256_2wg(
      %a: tensor<128x128xi8, #blocked_a>, %a_scale: tensor<128x8xi8, #scale>,
      %b: tensor<128x256xi8, #blocked>, %b_scale: tensor<256x8xi8, #scale>,
      %acc: tensor<128x256xf32, #blocked>) -> tensor<128x256xf32, #blocked> {
    %0 = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %acc
      lhs = e2m1 rhs = e2m1 {fastMath = false}
      : tensor<128x128xi8, #blocked_a>, tensor<128x8xi8, #scale>
      * tensor<128x256xi8, #blocked>, tensor<256x8xi8, #scale>
      -> tensor<128x256xf32, #blocked>
    tt.return %0 : tensor<128x256xf32, #blocked>
  }
}
