// RUN: triton-opt %s -split-input-file -verify-diagnostics

#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @invalid_no_m8_reg_basis(%x: tensor<8x16xf32, #mma>) -> tensor<8x16xf32, #mma> {
    // expected-error @+1 {{expected a unique M=8 register basis}}
    %y = ttpg.unpermute_mma_rows %x : tensor<8x16xf32, #mma>
    tt.return %y : tensor<8x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @invalid_missing_lane_m4_basis(%x: tensor<4x16xf32, #mma>) -> tensor<4x16xf32, #mma> {
    // expected-error @+1 {{expected lane[2..4] to map to M-row offsets {1, 2, 4}}}
    %y = ttpg.unpermute_mma_rows %x : tensor<4x16xf32, #mma>
    tt.return %y : tensor<4x16xf32, #mma>
  }
}

// -----

#mma_2cta = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], CGALayout = [[1, 0]], instrShape = [16, 16], vecSize = 2}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @invalid_multi_cta(%x: tensor<128x16xf32, #mma_2cta>) -> tensor<128x16xf32, #mma_2cta> {
    // expected-error @+1 {{multi-CTA layouts are not supported}}
    %y = ttpg.unpermute_mma_rows %x : tensor<128x16xf32, #mma_2cta>
    tt.return %y : tensor<128x16xf32, #mma_2cta>
  }
}

// -----

#mma_v1 = #ttg.ppu_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @invalid_mma_version(%x: tensor<64x16xf32, #mma_v1>) -> tensor<64x16xf32, #mma_v1> {
    // expected-error @+1 {{expected PPU0015/PPU0017/PPU0017Wgmma encoding}}
    %y = ttpg.unpermute_mma_rows %x : tensor<64x16xf32, #mma_v1>
    tt.return %y : tensor<64x16xf32, #mma_v1>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @invalid_elem_bits(%x: tensor<64x16xf8E4M3FN, #mma>) -> tensor<64x16xf8E4M3FN, #mma> {
    // expected-error @+1 {{expected 16-bit or 32-bit accumulator element type}}
    %y = ttpg.unpermute_mma_rows %x : tensor<64x16xf8E4M3FN, #mma>
    tt.return %y : tensor<64x16xf8E4M3FN, #mma>
  }
}
