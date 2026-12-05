// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts | FileCheck %s --check-prefix=LAYOUT
// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=80' -convert-triton-gpu-to-llvm-ppu='compute-capability=80' -convert-ppu-gpu-to-llvm | FileCheck %s --check-prefix=LOWER
// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=80' -convert-triton-gpu-to-llvm-ppu='compute-capability=80' -convert-ppu-gpu-to-llvm | mlir-translate -split-input-file -mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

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

// -----

// Pointer-valued local_load, adapted from Conversion/tritongpu_to_llvm.mlir.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LAYOUT-LABEL: @shared_memory_pointers
  // LAYOUT: ttg.local_load
  // LOWER-LABEL: @shared_memory_pointers
  // LOWER-NOT: ldmatrix
  // LOWER: llvm.ptrtoint {{.*}} : !llvm.ptr<1> to i64
  // LOWER: llvm.store {{.*}} : vector<2xi64>, !llvm.ptr<3>
  // LOWER: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi64>
  // LOWER: llvm.inttoptr {{.*}} : i64 to !llvm.ptr<1>
  // LOWER-NOT: ldmatrix
  // LOWER: llvm.return
  // LLVM-LABEL: @shared_memory_pointers(
  // LLVM: load <2 x i64>, ptr addrspace(3)
  // LLVM: inttoptr i64 {{.*}} to ptr addrspace(1)
  tt.func private @shared_memory_pointers(%ptrs: tensor<256x!tt.ptr<i32>, #blocked>) -> tensor<256x!tt.ptr<i32>, #blocked> {
    %alloc = ttg.local_alloc %ptrs : (tensor<256x!tt.ptr<i32>, #blocked>) -> !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable>
    %loaded = ttg.local_load %alloc : !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable> -> tensor<256x!tt.ptr<i32>, #blocked>
    tt.return %loaded : tensor<256x!tt.ptr<i32>, #blocked>
  }
}
