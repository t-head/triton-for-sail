// RUN: triton-opt %s -tritonppugpu-canonicalize-shared-layouts | FileCheck %s --check-prefix=LAYOUT
// RUN: triton-opt %s -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=80' -convert-triton-gpu-to-llvm-ppu='compute-capability=80' -convert-ppu-gpu-to-llvm | FileCheck %s --check-prefix=LOWER

#mma = #ttg.ppu_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [16, 16, 1, 1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LAYOUT: #ttg.ppu_aiu_shared
  // LAYOUT-SAME: versionMajor = 1
  // LAYOUT-NOT: #ttg.shared_linear
  // LOWER-LABEL: @ppu0010_legacy_reader
  // LOWER: ppu.ldmatrix
  tt.func private @ppu0010_legacy_reader(%arg: !ttg.memdesc<16x16xf16, #aiu, #smem>) -> tensor<16x16xf16, #dot> {
    %value = ttg.local_load %arg : !ttg.memdesc<16x16xf16, #aiu, #smem> -> tensor<16x16xf16, #dot>
    tt.return %value : tensor<16x16xf16, #dot>
  }
}
