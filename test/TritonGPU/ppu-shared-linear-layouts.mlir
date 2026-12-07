// RUN: triton-opt %s -split-input-file -tritonppu-aiu-lowering -tritonppugpu-canonicalize-shared-layouts | FileCheck %s --implicit-check-not=ttg.nvmma_shared
// RUN: triton-opt %s -split-input-file -tritonppu-aiu-lowering -tritonppugpu-canonicalize-shared-layouts -test-print-allocation -o /dev/null 2>&1 | FileCheck %s --check-prefix=ALLOC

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
    %stride_one = arith.constant 1 : i64
    %value = "tt.aiu_load"(%ptr, %zero, %zero, %extent, %extent, %extent, %stride_one) {order = array<i32: 1, 0>} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x16xf16, #blocked>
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
    %stride_one = arith.constant 1 : i64
    %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>} : (!tt.ptr<bf16>, i32, i32, i64, i64, i64, i64) -> tensor<64x128xbf16, #blocked>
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

// -----

// Canonicalization must not crop the root to the logical view shape.
// CHECK-NOT: #ttg.swizzled_shared
// CHECK-DAG: #[[$ROOT:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[0, 16\], \[1, 0\], \[2, 8\], \[4, 16\], \[8, 0\]\]}}{{.*}}alignment = 16>
// CHECK-DAG: #[[$TRANS:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[16, 0\], \[0, 1\], \[8, 2\], \[16, 4\], \[0, 8\]\]}}{{.*}}alignment = 16>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#trans = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @canonicalized_slice_transpose
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %{{.*}}[0, 0]
  // CHECK-SAME: -> !ttg.memdesc<16x16xf16, #[[$ROOT]], #smem, mutable, 16x32>
  // CHECK: %[[T:.*]] = ttg.memdesc_trans %[[VIEW]]
  // CHECK-SAME: -> !ttg.memdesc<16x16xf16, #[[$TRANS]], #smem, mutable, 32x16>
  // CHECK: ttg.local_load %[[T]]
  tt.func @canonicalized_slice_transpose(%arg: !ttg.memdesc<16x32xf16, #shared, #smem, mutable>) -> tensor<16x16xf16, #blocked> {
    %view = ttg.memdesc_subslice %arg [0, 0] : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x16xf16, #shared, #smem, mutable, 16x32>
    %transposed = ttg.memdesc_trans %view {order = array<i32: 1, 0>} : !ttg.memdesc<16x16xf16, #shared, #smem, mutable, 16x32> -> !ttg.memdesc<16x16xf16, #trans, #smem, mutable, 32x16>
    %value = ttg.local_load %transposed : !ttg.memdesc<16x16xf16, #trans, #smem, mutable, 32x16> -> tensor<16x16xf16, #blocked>
    tt.return %value : tensor<16x16xf16, #blocked>
  }

  // Nonzero column slices remain legal for ordinary readers.
  // CHECK-LABEL: @canonicalized_stage_slice_transpose
  // CHECK: %[[STAGE:.*]] = ttg.memdesc_index
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %[[STAGE]][0, 16]
  // CHECK-SAME: -> !ttg.memdesc<16x16xf16, #[[$ROOT]], #smem, mutable, 16x32>
  // CHECK: %[[T:.*]] = ttg.memdesc_trans %[[VIEW]]
  // CHECK-SAME: -> !ttg.memdesc<16x16xf16, #[[$TRANS]], #smem, mutable, 32x16>
  // CHECK: ttg.local_load %[[T]]
  tt.func @canonicalized_stage_slice_transpose(%arg: !ttg.memdesc<3x16x32xf16, #shared, #smem, mutable>, %index: i32) -> tensor<16x16xf16, #blocked> {
    %stage = ttg.memdesc_index %arg[%index] : !ttg.memdesc<3x16x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_subslice %stage [0, 16] : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x16xf16, #shared, #smem, mutable, 16x32>
    %transposed = ttg.memdesc_trans %view {order = array<i32: 1, 0>} : !ttg.memdesc<16x16xf16, #shared, #smem, mutable, 16x32> -> !ttg.memdesc<16x16xf16, #trans, #smem, mutable, 32x16>
    %value = ttg.local_load %transposed : !ttg.memdesc<16x16xf16, #trans, #smem, mutable, 32x16> -> tensor<16x16xf16, #blocked>
    tt.return %value : tensor<16x16xf16, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$NVMMA128:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[0, 16\], \[0, 32\], \[1, 8\], \[2, 16\], \[4, 32\]\]}}{{.*}}alignment = 1024>
// CHECK-DAG: #[[$NVMMA128T:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[16, 0\], \[32, 0\], \[8, 1\], \[16, 2\], \[32, 4\]\]}}{{.*}}alignment = 1024>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#trans = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @full_nvmma_input
  // CHECK-SAME: !ttg.memdesc<8x64xf16, #[[$NVMMA128]], #smem>
  // CHECK: ttg.local_load
  // CHECK-SAME: !ttg.memdesc<8x64xf16, #[[$NVMMA128]], #smem>
  tt.func @full_nvmma_input(%arg: !ttg.memdesc<8x64xf16, #shared, #smem>) -> tensor<8x64xf16, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<8x64xf16, #shared, #smem> -> tensor<8x64xf16, #blocked>
    tt.return %value : tensor<8x64xf16, #blocked>
  }
  // CHECK-LABEL: @full_nvmma_transposed_input
  // CHECK-SAME: !ttg.memdesc<64x8xf16, #[[$NVMMA128T]], #smem>
  // CHECK: ttg.local_load
  tt.func @full_nvmma_transposed_input(%arg: !ttg.memdesc<64x8xf16, #trans, #smem>) -> tensor<64x8xf16, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<64x8xf16, #trans, #smem> -> tensor<64x8xf16, #blocked>
    tt.return %value : tensor<64x8xf16, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$NVMMA32:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[0, 16\], \[1, 0\], \[2, 0\], \[4, 16\], \[8, 0\]\]}}{{.*}}alignment = 256>
// CHECK-DAG: #[[$NVMMA32T:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[16, 0\], \[0, 1\], \[0, 2\], \[16, 4\], \[0, 8\]\]}}{{.*}}alignment = 256>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#trans = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // ALLOC-LABEL: remark: nvmma_swizzle32
  // ALLOC: remark: offset = 0, size = 512
  // ALLOC: remark: size = 512
  // CHECK-LABEL: @nvmma_swizzle32
  // CHECK: %[[BUFFER:.*]] = ttg.local_alloc
  // CHECK-SAME: -> !ttg.memdesc<16x32xi8, #[[$NVMMA32]], #smem>
  // CHECK: ttg.local_load %[[BUFFER]]
  tt.func @nvmma_swizzle32(%arg: tensor<16x32xi8, #blocked>) -> tensor<16x32xi8, #blocked> {
    %alloc = ttg.local_alloc %arg : (tensor<16x32xi8, #blocked>) -> !ttg.memdesc<16x32xi8, #shared, #smem>
    %value = ttg.local_load %alloc : !ttg.memdesc<16x32xi8, #shared, #smem> -> tensor<16x32xi8, #blocked>
    tt.return %value : tensor<16x32xi8, #blocked>
  }
  // CHECK-LABEL: @nvmma_swizzle32_transposed
  // CHECK-SAME: !ttg.memdesc<32x16xi8, #[[$NVMMA32T]], #smem>
  // CHECK: ttg.local_load
  tt.func @nvmma_swizzle32_transposed(%arg: !ttg.memdesc<32x16xi8, #trans, #smem>) -> tensor<32x16xi8, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<32x16xi8, #trans, #smem> -> tensor<32x16xi8, #blocked>
    tt.return %value : tensor<32x16xi8, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$NVROOT:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[0, 16\], \[1, 0\], \[2, 8\], \[4, 16\], \[8, 0\]\]}}{{.*}}alignment = 512>
// CHECK-DAG: #[[$NVTRANS:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[16, 0\], \[0, 1\], \[8, 2\], \[16, 4\], \[0, 8\]\]}}{{.*}}alignment = 512>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#trans = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // ALLOC-LABEL: remark: nvmma_slice_transpose64
  // ALLOC: remark: offset = 0, size = 1024
  // ALLOC: remark: size = 1024
  // CHECK-LABEL: @nvmma_slice_transpose64
  // CHECK: %[[BUFFER:.*]] = ttg.local_alloc
  // CHECK-SAME: -> !ttg.memdesc<16x32xf16, #[[$NVROOT]], #smem>
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %[[BUFFER]][0, 16]
  // CHECK-SAME: -> !ttg.memdesc<16x16xf16, #[[$NVROOT]], #smem, 16x32>
  // CHECK: %[[TRANS:.*]] = ttg.memdesc_trans %[[VIEW]]
  // CHECK-SAME: -> !ttg.memdesc<16x16xf16, #[[$NVTRANS]], #smem, 32x16>
  // CHECK: ttg.local_load %[[TRANS]]
  tt.func @nvmma_slice_transpose64(%arg: tensor<16x32xf16, #blocked>) -> tensor<16x16xf16, #blocked> {
    %alloc = ttg.local_alloc %arg : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
    %view = ttg.memdesc_subslice %alloc [0, 16] : !ttg.memdesc<16x32xf16, #shared, #smem> -> !ttg.memdesc<16x16xf16, #shared, #smem, 16x32>
    %transposed = ttg.memdesc_trans %view {order = array<i32: 1, 0>} : !ttg.memdesc<16x16xf16, #shared, #smem, 16x32> -> !ttg.memdesc<16x16xf16, #trans, #smem, 32x16>
    %value = ttg.local_load %transposed : !ttg.memdesc<16x16xf16, #trans, #smem, 32x16> -> tensor<16x16xf16, #blocked>
    tt.return %value : tensor<16x16xf16, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$NVZERO:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[16, 0\], \[32, 0\], \[64, 0\]\]}}{{.*}}alignment = 128>
// CHECK-DAG: #[[$NVZEROT:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[0, 16\], \[0, 32\], \[0, 64\]\]}}{{.*}}alignment = 128>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#trans = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // ALLOC-LABEL: remark: nvmma_transpose_zero_swizzle
  // ALLOC: remark: offset = 0, size = 2048
  // ALLOC: remark: size = 2048
  // CHECK-LABEL: @nvmma_transpose_zero_swizzle
  // CHECK: %[[BUFFER:.*]] = ttg.local_alloc
  // CHECK-SAME: -> !ttg.memdesc<128x16xi8, #[[$NVZERO]], #smem>
  // CHECK: %[[TRANS:.*]] = ttg.memdesc_trans %[[BUFFER]]
  // CHECK-SAME: -> !ttg.memdesc<16x128xi8, #[[$NVZEROT]], #smem>
  // CHECK: ttg.local_load %[[TRANS]]
  tt.func @nvmma_transpose_zero_swizzle(%arg: tensor<128x16xi8, #blocked>) -> tensor<16x128xi8, #blocked> {
    %alloc = ttg.local_alloc %arg : (tensor<128x16xi8, #blocked>) -> !ttg.memdesc<128x16xi8, #shared, #smem>
    %transposed = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>} : !ttg.memdesc<128x16xi8, #shared, #smem> -> !ttg.memdesc<16x128xi8, #trans, #smem>
    %value = ttg.local_load %transposed : !ttg.memdesc<16x128xi8, #trans, #smem> -> tensor<16x128xi8, #blocked>
    tt.return %value : tensor<16x128xi8, #blocked>
  }
}

// -----

// CHECK: #[[$NVSTAGE:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 8\], \[0, 16\], \[1, 4\], \[2, 8\], \[4, 16\], \[8, 0\], \[16, 0\]\]}}{{.*}}alignment = 1024>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // ALLOC-LABEL: remark: nvmma_stage_prefix
  // ALLOC: remark: offset = 0, size = 28672
  // ALLOC: remark: size = 28672
  // CHECK-LABEL: @nvmma_stage_prefix
  // CHECK: %[[BUFFER:.*]] = ttg.local_alloc
  // CHECK-SAME: !ttg.memdesc<7x32x32xf32, #[[$NVSTAGE]], #smem, mutable>
  // CHECK: %[[PREFIX:.*]] = ttg.memdesc_subslice %[[BUFFER]][3, 0, 0]
  // CHECK-SAME: -> !ttg.memdesc<3x32x32xf32, #[[$NVSTAGE]], #smem, mutable, 7x32x32>
  // CHECK: %[[STAGE:.*]] = ttg.memdesc_index %[[PREFIX]]
  // CHECK-SAME: -> !ttg.memdesc<32x32xf32, #[[$NVSTAGE]], #smem, mutable>
  // CHECK: ttg.local_store %{{.*}}, %[[STAGE]]
  // CHECK: ttg.local_load %[[STAGE]]
  tt.func @nvmma_stage_prefix(%arg: tensor<32x32xf32, #blocked>, %index: i32) -> tensor<32x32xf32, #blocked> {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<7x32x32xf32, #shared, #smem, mutable>
    %prefix = ttg.memdesc_subslice %alloc [3, 0, 0] : !ttg.memdesc<7x32x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<3x32x32xf32, #shared, #smem, mutable, 7x32x32>
    %stage = ttg.memdesc_index %prefix[%index] : !ttg.memdesc<3x32x32xf32, #shared, #smem, mutable, 7x32x32> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    ttg.local_store %arg, %stage : tensor<32x32xf32, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %value = ttg.local_load %stage : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return %value : tensor<32x32xf32, #blocked>
  }
}

// -----

// CHECK: #[[$NV1D:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1\], \[2\], \[4\], \[8\], \[16\], \[32\]\]}}{{.*}}alignment = 128>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, rank = 1}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @nvmma_rank1
  // CHECK-SAME: !ttg.memdesc<64xi32, #[[$NV1D]], #smem>
  // CHECK: ttg.local_load
  tt.func @nvmma_rank1(%arg: !ttg.memdesc<64xi32, #shared, #smem>) -> tensor<64xi32, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<64xi32, #shared, #smem> -> tensor<64xi32, #blocked>
    tt.return %value : tensor<64xi32, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$NV3D:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 0, 1\], \[0, 0, 2\], \[0, 0, 4\], \[0, 0, 8\], \[0, 1, 0\], \[0, 2, 4\], \[1, 0, 8\], \[2, 0, 0\], \[4, 0, 0\], \[8, 0, 0\], \[16, 0, 0\], \[0, 0, 16\], \[0, 0, 32\]\]}}{{.*}}alignment = 512>
// CHECK-DAG: #[[$NV3DT:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[1, 0, 0\], \[2, 0, 0\], \[4, 0, 0\], \[8, 0, 0\], \[0, 0, 4\], \[4, 0, 8\], \[8, 0, 16\], \[0, 1, 0\], \[0, 2, 0\], \[0, 0, 1\], \[0, 0, 2\], \[16, 0, 0\], \[32, 0, 0\]\]}}{{.*}}alignment = 512>
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 4, 8], warpsPerCTA = [1, 1, 1], order = [2, 1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 32, rank = 3}>
#trans = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 32, rank = 3}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @nvmma_rank3
  // CHECK-SAME: !ttg.memdesc<32x4x64xf32, #[[$NV3D]], #smem>
  // CHECK: ttg.local_load
  tt.func @nvmma_rank3(%arg: !ttg.memdesc<32x4x64xf32, #shared, #smem>) -> tensor<32x4x64xf32, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<32x4x64xf32, #shared, #smem> -> tensor<32x4x64xf32, #blocked>
    tt.return %value : tensor<32x4x64xf32, #blocked>
  }
  // CHECK-LABEL: @nvmma_rank3_transposed
  // CHECK-SAME: !ttg.memdesc<64x4x32xf32, #[[$NV3DT]], #smem>
  // CHECK: ttg.local_load
  tt.func @nvmma_rank3_transposed(%arg: !ttg.memdesc<64x4x32xf32, #trans, #smem>) -> tensor<64x4x32xf32, #blocked> {
    %value = ttg.local_load %arg : !ttg.memdesc<64x4x32xf32, #trans, #smem> -> tensor<64x4x32xf32, #blocked>
    tt.return %value : tensor<64x4x32xf32, #blocked>
  }
}

// -----

// FP4's zero offset basis must survive: each stage occupies 1024, not 512 bytes.
// CHECK: #[[$NVFP4:[a-zA-Z0-9_]+]] = #ttg.shared_linear<{offset = {{\[\[0, 1\], \[0, 2\], \[0, 4\], \[0, 0\], \[0, 8\], \[0, 16\], \[0, 32\], \[1, 8\], \[2, 16\], \[4, 32\]\]}}{{.*}}alignment = 1024>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, fp4Padded = true}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // ALLOC-LABEL: remark: nvmma_fp4_stage_view
  // ALLOC: remark: offset = 0, size = 3072
  // ALLOC: remark: size = 3072
  // CHECK-LABEL: @nvmma_fp4_stage_view
  // CHECK: %[[BUFFER:.*]] = ttg.local_alloc
  // CHECK-SAME: !ttg.memdesc<3x8x64xi8, #[[$NVFP4]], #smem, mutable>
  // CHECK: %[[STAGE:.*]] = ttg.memdesc_index %[[BUFFER]]
  // CHECK-SAME: -> !ttg.memdesc<8x64xi8, #[[$NVFP4]], #smem, mutable>
  // CHECK: ttg.local_store %{{.*}}, %[[STAGE]]
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %[[STAGE]][0, 32]
  // CHECK-SAME: -> !ttg.memdesc<8x32xi8, #[[$NVFP4]], #smem, mutable, 8x64>
  // CHECK: ttg.local_load %[[VIEW]]
  tt.func @nvmma_fp4_stage_view(%arg: tensor<8x64xi8, #blocked>, %index: i32) -> tensor<8x32xi8, #blocked> {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x8x64xi8, #shared, #smem, mutable>
    %stage = ttg.memdesc_index %alloc[%index] : !ttg.memdesc<3x8x64xi8, #shared, #smem, mutable> -> !ttg.memdesc<8x64xi8, #shared, #smem, mutable>
    ttg.local_store %arg, %stage : tensor<8x64xi8, #blocked> -> !ttg.memdesc<8x64xi8, #shared, #smem, mutable>
    %view = ttg.memdesc_subslice %stage [0, 32] : !ttg.memdesc<8x64xi8, #shared, #smem, mutable> -> !ttg.memdesc<8x32xi8, #shared, #smem, mutable, 8x64>
    %value = ttg.local_load %view : !ttg.memdesc<8x32xi8, #shared, #smem, mutable, 8x64> -> tensor<8x32xi8, #blocked>
    tt.return %value : tensor<8x32xi8, #blocked>
  }
}
