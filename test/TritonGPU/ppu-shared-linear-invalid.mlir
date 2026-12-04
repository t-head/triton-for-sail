// RUN: triton-opt %s -tritonppugpu-canonicalize-shared-layouts -verify-diagnostics

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 2, AIUStrategy = [32, 16, 1, 1, 64], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{PPU0015 TSM requires a physical SharedLinear layout}}
  tt.func private @reject_legacy_v2(%arg: !ttg.memdesc<16x32xf16, #aiu, #smem>) {
    tt.return
  }
}
