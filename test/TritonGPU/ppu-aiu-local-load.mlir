// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=89' -convert-triton-gpu-to-llvm-ppu='compute-capability=89' -convert-ppu-gpu-to-llvm | FileCheck %s
// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=89' -convert-triton-gpu-to-llvm-ppu='compute-capability=89' -convert-ppu-gpu-to-llvm | mlir-translate -split-input-file -mlir-to-llvmir | FileCheck %s --check-prefix=LLVM
// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=89' -convert-triton-gpu-to-llvm-ppu='compute-capability=89 bulk-reader-plan=1' -convert-ppu-gpu-to-llvm | FileCheck %s --check-prefix=ALT
// RUN: not triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu='compute-capability=89 bulk-reader-plan=2' -o /dev/null 2>&1 | FileCheck %s --check-prefix=INVALIDPLAN
// INVALIDPLAN: bulk-reader-plan must be 0 or 1; tuning requires PPU0015

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @linear_root_bulk_a
  // CHECK: ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16
  tt.func private @linear_root_bulk_a(%arg: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>) -> tensor<16x16xf16, #dot> {
    %0 = ttg.local_load %arg : !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32> -> tensor<16x16xf16, #dot>
    tt.return %0 : tensor<16x16xf16, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @linear_root_bulk_b_transpose
  // CHECK: ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.trans.b16
  tt.func private @linear_root_bulk_b_transpose(%arg: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>) -> tensor<16x16xf16, #dot> {
    %0 = ttg.local_load %arg : !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32> -> tensor<16x16xf16, #dot>
    tt.return %0 : tensor<16x16xf16, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @linear_root_ordinary_half
  // CHECK-NOT: ppu.ldmatrix.swzl
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x2.shared.b16
  tt.func private @linear_root_ordinary_half(%arg: !ttg.memdesc<8x16xf16, #linear, #smem, mutable, 16x32>) -> tensor<8x16xf16, #dot> {
    %0 = ttg.local_load %arg : !ttg.memdesc<8x16xf16, #linear, #smem, mutable, 16x32> -> tensor<8x16xf16, #dot>
    tt.return %0 : tensor<8x16xf16, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // LLVM-LABEL: @linear_root_ordinary_quarter
  // LLVM: call i32 asm
  // LLVM-SAME: ppu.ldmatrix.sync.aligned.m8n8.x1.shared.b16
  // CHECK-LABEL: @linear_root_ordinary_quarter
  // CHECK-NOT: ppu.ldmatrix.swzl
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x1.shared.b16
  tt.func private @linear_root_ordinary_quarter(%arg: !ttg.memdesc<8x8xf16, #linear, #smem, mutable, 16x32>) -> tensor<8x8xf16, #dot> {
    %0 = ttg.local_load %arg : !ttg.memdesc<8x8xf16, #linear, #smem, mutable, 16x32> -> tensor<8x8xf16, #dot>
    tt.return %0 : tensor<8x8xf16, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
#linear = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [4, 1], [8, 2], [16, 4], [0, 8]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @linear_root_fp32_transpose
  // CHECK: ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.trans.b32
  tt.func private @linear_root_fp32_transpose(%arg: !ttg.memdesc<16x8xf32, #linear, #smem, mutable, 32x16>) -> tensor<16x8xf32, #dot> {
    %0 = ttg.local_load %arg : !ttg.memdesc<16x8xf32, #linear, #smem, mutable, 32x16> -> tensor<16x8xf32, #dot>
    tt.return %0 : tensor<16x8xf32, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @linear_root_ordinary_full
  // CHECK: llvm.cond_br
  // CHECK: ppu.ldmatrix.swzl
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16
  tt.func private @linear_root_ordinary_full(%arg: !ttg.memdesc<16x16xf16, #linear, #smem>) -> tensor<16x16xf16, #dot> {
    %0 = ttg.local_load %arg {ppu.bulk_reader_plan = 1 : i32} : !ttg.memdesc<16x16xf16, #linear, #smem> -> tensor<16x16xf16, #dot>
    tt.return %0 : tensor<16x16xf16, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[8, 0], [0, 2], [0, 4], [1, 0], [2, 0], [4, 0], [0, 1], [0, 8], [0, 16]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @linear_root_permuted_register_routing
  // CHECK: ppu.ldmatrix
  // CHECK: llvm.return
  tt.func private @linear_root_permuted_register_routing(%arg: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>) -> tensor<16x16xf16, #dot> {
    %0 = ttg.local_load %arg : !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32> -> tensor<16x16xf16, #dot>
    tt.return %0 : tensor<16x16xf16, #dot>
  }
}

// -----

// Pointer-valued local_load, adapted from Conversion/tritongpu_to_llvm.mlir.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @shared_memory_pointers
  // CHECK-NOT: ldmatrix
  // CHECK: llvm.ptrtoint {{.*}} : !llvm.ptr<1> to i64
  // CHECK: llvm.store {{.*}} : vector<2xi64>, !llvm.ptr<3>
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi64>
  // CHECK: llvm.inttoptr {{.*}} : i64 to !llvm.ptr<1>
  // CHECK-NOT: ldmatrix
  // CHECK: llvm.return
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

// Rank two reaches the bulk reader's element-type guard on cc89.
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @shared_memory_pointers_2d
  // CHECK-NOT: ldmatrix
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi64>
  // CHECK: llvm.inttoptr {{.*}} : i64 to !llvm.ptr<1>
  // CHECK-NOT: ldmatrix
  // CHECK: llvm.return
  // LLVM-LABEL: @shared_memory_pointers_2d(
  // LLVM: load <2 x i64>, ptr addrspace(3)
  // LLVM: inttoptr i64 {{.*}} to ptr addrspace(1)
  tt.func private @shared_memory_pointers_2d(%arg: !ttg.memdesc<16x16x!tt.ptr<i32>, #linear, #smem>) -> tensor<16x16x!tt.ptr<i32>, #blocked> {
    %loaded = ttg.local_load %arg : !ttg.memdesc<16x16x!tt.ptr<i32>, #linear, #smem> -> tensor<16x16x!tt.ptr<i32>, #blocked>
    tt.return %loaded : tensor<16x16x!tt.ptr<i32>, #blocked>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @bulk_reader_legacy_override
  // CHECK: %[[LONE:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK: %[[LSTRIDE:.*]] = llvm.mlir.constant(32 : i32)
  // CHECK: "ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.trans.b16{{.*}}"{{.*}} %{{[^,]+}}, %[[LONE]], %[[LSTRIDE]], %[[LONE]]
  // ALT-LABEL: @bulk_reader_legacy_override
  // ALT: %[[LONE:.*]] = llvm.mlir.constant(1 : i32)
  // ALT: %[[LSTRIDE:.*]] = llvm.mlir.constant(32 : i32)
  // ALT: "ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.trans.b16{{.*}}"{{.*}} %{{[^,]+}}, %[[LONE]], %[[LSTRIDE]], %[[LONE]]
  tt.func private @bulk_reader_legacy_override(%arg: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>) -> tensor<16x16xf16, #dot> {
    %0 = ttg.local_load %arg {ppu.bulk_reader_plan = 0 : i32} : !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32> -> tensor<16x16xf16, #dot>
    tt.return %0 : tensor<16x16xf16, #dot>
  }

  // CHECK-LABEL: @bulk_reader_alternate_override
  // CHECK: %[[AONE:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK: %[[ASTRIDE:.*]] = llvm.mlir.constant(32 : i32)
  // CHECK: "ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.trans.b16{{.*}}"{{.*}} %{{[^,]+}}, %[[ASTRIDE]], %[[AONE]], %[[AONE]]
  // ALT-LABEL: @bulk_reader_alternate_override
  // ALT: %[[AONE:.*]] = llvm.mlir.constant(1 : i32)
  // ALT: %[[ASTRIDE:.*]] = llvm.mlir.constant(32 : i32)
  // ALT: "ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.trans.b16{{.*}}"{{.*}} %{{[^,]+}}, %[[ASTRIDE]], %[[AONE]], %[[AONE]]
  tt.func private @bulk_reader_alternate_override(%arg: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>) -> tensor<16x16xf16, #dot> {
    %0 = ttg.local_load %arg {ppu.bulk_reader_plan = 1 : i32} : !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32> -> tensor<16x16xf16, #dot>
    tt.return %0 : tensor<16x16xf16, #dot>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 8], [2, 16], [4, 32], [8, 0], [16, 0], [32, 0], [64, 0]], block = []}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @ordinary_swizzle_bulk_routing
  // CHECK: llvm.cond_br
  // CHECK: ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4
  // CHECK: nvvm.shfl.sync
  // CHECK: ppu.ldmatrix.sync.aligned
  // LLVM-LABEL: @ordinary_swizzle_bulk_routing
  // LLVM: br i1
  // LLVM: ppu.ldmatrix.swzl
  // LLVM: llvm.nvvm.shfl
  // ALT-LABEL: @ordinary_swizzle_bulk_routing
  // ALT: ppu.ldmatrix.swzl
  tt.func private @ordinary_swizzle_bulk_routing(%arg: !ttg.memdesc<128x128xf16, #linear, #smem, mutable>) -> tensor<128x128xf16, #dot> {
    %0 = ttg.local_load %arg {ppu.bulk_reader_plan = 1 : i32} : !ttg.memdesc<128x128xf16, #linear, #smem, mutable> -> tensor<128x128xf16, #dot>
    tt.return %0 : tensor<128x128xf16, #dot>
  }
}
