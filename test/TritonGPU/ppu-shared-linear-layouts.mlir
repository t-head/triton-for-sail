// RUN: triton-opt %s -split-input-file -tritonppu-aiu-lowering -tritonppugpu-canonicalize-shared-layouts | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-NOT: ppu_aiu_shared
  // CHECK: #ttg.shared_linear
  // CHECK-LABEL: @narrow_aiu_root
  // CHECK: ttg.local_alloc
  // CHECK-SAME: memdesc<16x32xf16
  // CHECK: ttg.memdesc_subslice
  // CHECK-SAME: memdesc<16x16xf16
  // CHECK: async_aiu_copy_global_to_local
  // CHECK: ttg.async_wait
  // CHECK: ttg.local_load
  tt.func @narrow_aiu_root(%ptr: !tt.ptr<f16>) -> tensor<16x16xf16, #blocked> {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %value = "tt.aiu_load"(%ptr, %zero, %zero, %extent, %extent) {order = array<i32: 1, 0>} : (!tt.ptr<f16>, i32, i32, i64, i64) -> tensor<16x16xf16, #blocked>
    tt.return %value : tensor<16x16xf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-NOT: ppu_aiu_shared
  // CHECK: #ttg.shared_linear
  // CHECK-LABEL: @wide_aiu_root
  // CHECK: ttg.local_alloc
  // CHECK-SAME: memdesc<64x128xbf16
  // CHECK-NOT: ttg.memdesc_subslice
  // CHECK: async_aiu_copy_global_to_local
  // CHECK: ttg.local_load
  tt.func @wide_aiu_root(%ptr: !tt.ptr<bf16>) -> tensor<64x128xbf16, #blocked> {
    %zero = arith.constant 0 : i32
    %rows = arith.constant 64 : i64
    %cols = arith.constant 128 : i64
    %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols) {order = array<i32: 1, 0>} : (!tt.ptr<bf16>, i32, i32, i64, i64) -> tensor<64x128xbf16, #blocked>
    tt.return %value : tensor<64x128xbf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-NOT: #ttg.swizzled_shared
  // CHECK: #ttg.shared_linear
  // CHECK-SAME: alignment = 16
  // CHECK-LABEL: @ordinary_shared_input
  // CHECK: ttg.local_load
  tt.func @ordinary_shared_input(%arg: !ttg.memdesc<16x32xf16, #shared, #smem>) -> tensor<16x32xf16, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
    tt.return %value : tensor<16x32xf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#padded = #ttg.padded_shared<[32:+4] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0]], block = []}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: #ttg.padded_shared<[32:+4]
  // CHECK-LABEL: @explicit_padded_remains
  // CHECK: ttg.local_load
  tt.func private @explicit_padded_remains(%arg: !ttg.memdesc<4x32xf32, #padded, #smem>) -> tensor<4x32xf32, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<4x32xf32, #padded, #smem> -> tensor<4x32xf32, #blocked>
    tt.return %value : tensor<4x32xf32, #blocked>
  }
}
