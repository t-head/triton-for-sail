// RUN: triton-opt %s -split-input-file -tritonppugpu-canonicalize-shared-layouts -allocate-shared-memory-ppu='compute-capability=89' -convert-triton-gpu-to-llvm-ppu='compute-capability=89' -convert-ppu-gpu-to-llvm -verify-diagnostics | FileCheck %s

#aiu = #ttg.ppu_aiu_shared<{versionMajor = 2, AIUStrategy = [32, 16, 1, 1, 64], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{PPU0015 TSM requires a physical SharedLinear layout}}
  tt.func private @reject_legacy_v2(%arg: !ttg.memdesc<16x32xf16, #aiu, #smem>) {
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // Adding the column-16 origin breaks the swizzle and writes row 15 out of bounds.
  tt.func @reject_column_16_origin(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 16] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    // expected-error @+2 {{PPU0015 AIU copy requires a provably zero in-root logical origin; nonzero or unknown descriptor offsets are unsupported}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%extent, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // The descriptor's runtime origin is block-uniform, but not proven zero.
  tt.func private @reject_unknown_narrow_origin(%ptr: !tt.ptr<f16>, %view: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    // expected-error @+2 {{PPU0015 AIU copy requires a provably zero in-root logical origin; nonzero or unknown descriptor offsets are unsupported}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%extent, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // A zero origin alone cannot make an unswizzled physical root AIU-compatible.
  tt.func @reject_unsupported_physical_root(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    // expected-error @+2 {{PPU0015 AIU copy has unsupported physical shared root or warp count}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%rows, %cols][%cols, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 8], [2, 16], [4, 32], [8, 0], [16, 0], [0, 64]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // The four-warp plan orders panels differently from this one-warp root.
  tt.func @reject_physical_root_warp_mismatch(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %rows = arith.constant 32 : i64
    %cols = arith.constant 128 : i64
    %stride_one = arith.constant 1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #linear, #smem, mutable>
    // expected-error @+2 {{PPU0015 AIU copy has unsupported physical shared root or warp count}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%rows, %cols][%cols, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<32x128xf16, #linear, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // A possible nonzero origin does not invalidate provably zero descriptor fields.
  // CHECK-LABEL: @accept_zero_narrow_origin
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func @accept_zero_narrow_origin(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%extent, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @accept_padded_source
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func @accept_padded_source(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant 32 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @accept_overlapping_source
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func @accept_overlapping_source(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant 8 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @accept_nonzero_source_coords
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func @accept_nonzero_source_coords(%ptr: !tt.ptr<f16>) {
    %row = arith.constant 3 : i32
    %col = arith.constant 5 : i32
    %extent = arith.constant 64 : i64
    %stride_one = arith.constant 1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%row, %col][%extent, %extent][%extent, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @accept_unknown_source_row_stride
  // CHECK-NOT: assert
  // CHECK-NOT: llvm.trap
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  // CHECK-NOT: assert
  // CHECK-NOT: llvm.trap
  // CHECK: llvm.return
  // CHECK-NOT: assert
  // CHECK-NOT: llvm.trap
  tt.func @accept_unknown_source_row_stride(%ptr: !tt.ptr<f16>, %row_stride: i64) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @accept_large_source_pitch
  // CHECK: %[[LARGE_PITCH:.*]] = llvm.mlir.constant({{(4294967296|8589934592)}} : i64) : i64
  // CHECK-NOT: llvm.trunc %[[LARGE_PITCH]]
  // CHECK: llvm.inline_asm {{.*}}ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  // CHECK-SAME: , "r,l,r,r,r,r,r,r,l,l,r,r,r,r{{[^"]*}}"
  // CHECK-SAME: : ({{.*}}i64{{.*}}) -> !llvm.void
  // CHECK-NOT: llvm.trunc %[[LARGE_PITCH]]
  // CHECK: llvm.return
  tt.func @accept_large_source_pitch(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant 4294967296 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // A uniform runtime stage index moves the base, not the in-root origin.
  // CHECK-LABEL: @accept_dynamic_stage_zero_narrow_origin
  // CHECK: llvm.getelementptr
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func @accept_dynamic_stage_zero_narrow_origin(%ptr: !tt.ptr<f16>, %stage: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %index = arith.andi %stage, %one : i32
    %stages = ttg.local_alloc : () -> !ttg.memdesc<2x16x32xf16, #linear, #smem, mutable>
    %root = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%extent, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // A full-root type proves zero origin even for an opaque descriptor argument.
  // CHECK-LABEL: @accept_full_64b_root
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func private @accept_full_64b_root(%ptr: !tt.ptr<f16>, %root: !ttg.memdesc<16x32xf16, #linear, #smem, mutable>) {
    %zero = arith.constant 0 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%rows, %cols][%cols, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 8], [2, 16], [4, 32], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @accept_full_128b_root
  // CHECK: ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16
  tt.func private @accept_full_128b_root(%ptr: !tt.ptr<f16>, %root: !ttg.memdesc<16x64xf16, #linear, #smem, mutable>) {
    %zero = arith.constant 0 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 64 : i64
    %stride_one = arith.constant 1 : i64
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%rows, %cols][%cols, %stride_one] %root : !tt.ptr<f16> -> !ttg.memdesc<16x64xf16, #linear, #smem, mutable>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reject_nonunit_source_inner_stride(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %inner_stride = arith.constant 2 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    // expected-error @+2 {{AIU loads require a unit contiguous stride and a positive row byte stride fitting in 40 bits}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%extent, %inner_stride] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reject_zero_source_row_stride(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant 0 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    // expected-error @+2 {{AIU loads require a unit contiguous stride and a positive row byte stride fitting in 40 bits}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reject_negative_source_row_stride(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant -1 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    // expected-error @+2 {{AIU loads require a unit contiguous stride and a positive row byte stride fitting in 40 bits}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reject_source_row_byte_stride_40bit(%ptr: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %extent = arith.constant 16 : i64
    %stride_one = arith.constant 1 : i64
    %row_stride = arith.constant 549755813888 : i64
    %root = ttg.local_alloc : () -> !ttg.memdesc<16x32xf16, #linear, #smem, mutable>
    %view = ttg.memdesc_subslice %root[0, 0] : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    // expected-error @+2 {{AIU loads require a unit contiguous stride and a positive row byte stride fitting in 40 bits}}
    // expected-error @+1 {{failed to legalize operation 'ttpg.async_aiu_copy_global_to_local' that was explicitly marked illegal}}
    %token = ttpg.async_aiu_copy_global_to_local %ptr[%zero, %zero][%extent, %extent][%row_stride, %stride_one] %view : !tt.ptr<f16> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable, 16x32>
    %group = ttg.async_commit_group tokens %token
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}
