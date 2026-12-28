// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts | FileCheck %s --check-prefix=LAYOUT
// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=80' -convert-triton-gpu-to-llvm-ppu='compute-capability=80' -convert-ppu-gpu-to-llvm -verify-diagnostics | FileCheck %s --check-prefix=LOWER
// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=80' -convert-triton-gpu-to-llvm-ppu='compute-capability=80' -convert-ppu-gpu-to-llvm -verify-diagnostics | mlir-translate -split-input-file -mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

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

// -----

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [16, 16, 1, 1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LAYOUT-LABEL: @reject_legacy_negative_row_stride
  // LAYOUT: async_aiu_copy_global_to_local
  tt.func @reject_legacy_negative_row_stride(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant -16 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>
    // expected-error @+2 {{PPU0010 AIU loads require dense rows and a unit contiguous stride}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [16, 16, 1, 1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LAYOUT-LABEL: @reject_legacy_negative_row_unknown_width
  // LAYOUT: async_aiu_copy_global_to_local
  tt.func @reject_legacy_negative_row_unknown_width(%ptr: !tt.ptr<f16>, %cols: i64) {
    %zero = arith.constant 0 : i32
    %rows = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant -16 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>
    // expected-error @+2 {{PPU0010 AIU loads require dense rows and a unit contiguous stride}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%rows, %cols][%row_stride, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [16, 16, 1, 1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LAYOUT-LABEL: @reject_legacy_nondense_row_stride
  // LAYOUT: async_aiu_copy_global_to_local
  tt.func @reject_legacy_nondense_row_stride(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant 32 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>
    // expected-error @+2 {{PPU0010 AIU loads require dense rows and a unit contiguous stride}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [64, 16, 1, 1, 4], order = [1, 0]}>
#trans = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [64, 16, 1, 1, 4], order = [0, 1]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LAYOUT-LABEL: @aiu_transposed_slice
  // LAYOUT: ttg.memdesc_trans
  // LOWER-LABEL: @aiu_transposed_slice
  // LOWER: llvm.load
  tt.func private @aiu_transposed_slice(%arg: !ttg.memdesc<16x64xf16, #aiu, #smem>) -> tensor<32x16xf16, #blocked> {
    %slice = ttg.memdesc_subslice %arg[0, 32] : !ttg.memdesc<16x64xf16, #aiu, #smem> -> !ttg.memdesc<16x32xf16, #aiu, #smem, 16x64>
    %view = ttg.memdesc_trans %slice {order = array<i32: 1, 0>} : !ttg.memdesc<16x32xf16, #aiu, #smem, 16x64> -> !ttg.memdesc<32x16xf16, #trans, #smem, 64x16>
    %val = ttg.local_load %view : !ttg.memdesc<32x16xf16, #trans, #smem, 64x16> -> tensor<32x16xf16, #blocked>
    tt.return %val : tensor<32x16xf16, #blocked>
  }
}

// -----

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [32, 16, 1, 1, 1], order = [1, 0]}>
#trans = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [32, 16, 1, 1, 1], order = [0, 1]}>
#mma = #ttg.ppu_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // LOWER-LABEL: @aiu_int8_transpose
  // LOWER-NOT: ldmatrix
  // LOWER: llvm.load
  // LOWER-NOT: ldmatrix
  // LOWER: llvm.return
  tt.func private @aiu_int8_transpose(%arg: !ttg.memdesc<16x32xi8, #aiu, #smem>) -> tensor<32x16xi8, #dot> {
    %view = ttg.memdesc_trans %arg {order = array<i32: 1, 0>} : !ttg.memdesc<16x32xi8, #aiu, #smem> -> !ttg.memdesc<32x16xi8, #trans, #smem>
    %val = ttg.local_load %view : !ttg.memdesc<32x16xi8, #trans, #smem> -> tensor<32x16xi8, #dot>
    tt.return %val : tensor<32x16xi8, #dot>
  }
}
