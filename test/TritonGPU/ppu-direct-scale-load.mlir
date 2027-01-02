// RUN: triton-opt %s -split-input-file -triton-ppu-gpu-tma-lowering | FileCheck %s
// RUN: triton-opt %s -split-input-file -triton-ppu-gpu-tma-lowering -triton-ppu-gpu-tma-lowering | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear_contig = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear_noncontig = #ttg.linear<{register = [[1, 0], [0, 1]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 2]], warp = [[32, 0], [64, 0]], block = []}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [32, 128, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @direct_load_contiguous_scale
  // CHECK: ttg.convert_layout %arg2 : tensor<128x4x!tt.ptr<i8>, #blocked> -> tensor<128x4x!tt.ptr<i8>, #linear>
  // CHECK: %[[SA:.*]] = tt.load %{{.*}} : tensor<128x4x!tt.ptr<i8>, #linear>
  // CHECK-NOT: ttg.convert_layout %[[SA]]
  // CHECK: ttpg.warp_group_dot_scaled %arg0 scale %[[SA]]
  tt.func @direct_load_contiguous_scale(
      %a: !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem>,
      %b: !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem>,
      %sa_ptr: tensor<128x4x!tt.ptr<i8>, #blocked> {tt.contiguity = dense<[1, 4]> : tensor<2xi32>},
      %sb: tensor<128x4xi8, #linear_contig>,
      %acc: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %sa_blk = tt.load %sa_ptr : tensor<128x4x!tt.ptr<i8>, #blocked>
    %sa_lin = ttg.convert_layout %sa_blk : tensor<128x4xi8, #blocked> -> tensor<128x4xi8, #linear_contig>
    %d = ttpg.warp_group_dot_scaled %a scale %sa_lin, %b scale %sb, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem> * !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem> -> tensor<128x128xf32, #mma>, tensor<128x4xi8, #linear_contig>, tensor<128x4xi8, #linear_contig>
    tt.return %d : tensor<128x128xf32, #mma>
  }

  // A contiguous register layout alone cannot prove pointer contiguity.
  // CHECK-LABEL: tt.func @skip_unproven_pointer_contiguity
  // CHECK: %[[RAW:.*]] = tt.load %arg2 : tensor<128x4x!tt.ptr<i8>, #blocked>
  // CHECK: ttg.convert_layout %[[RAW]] : tensor<128x4xi8, #blocked> -> tensor<128x4xi8, #linear>
  tt.func @skip_unproven_pointer_contiguity(
      %a: !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem>,
      %b: !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem>,
      %sa_ptr: tensor<128x4x!tt.ptr<i8>, #blocked>,
      %sb: tensor<128x4xi8, #linear_contig>,
      %acc: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %sa_blk = tt.load %sa_ptr : tensor<128x4x!tt.ptr<i8>, #blocked>
    %sa_lin = ttg.convert_layout %sa_blk : tensor<128x4xi8, #blocked> -> tensor<128x4xi8, #linear_contig>
    %d = ttpg.warp_group_dot_scaled %a scale %sa_lin, %b scale %sb, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem> * !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem> -> tensor<128x128xf32, #mma>, tensor<128x4xi8, #linear_contig>, tensor<128x4xi8, #linear_contig>
    tt.return %d : tensor<128x128xf32, #mma>
  }

  // Negative control: non-contiguous register bases must keep convert_layout.
  // CHECK-LABEL: tt.func @skip_noncontiguous_scale_load
  // CHECK: %[[SA2:.*]] = tt.load %arg2 : tensor<128x4x!tt.ptr<i8>, #blocked>
  // CHECK: ttg.convert_layout %[[SA2]] : tensor<128x4xi8, #blocked> -> tensor<128x4xi8, #linear1>
  tt.func @skip_noncontiguous_scale_load(
      %a: !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem>,
      %b: !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem>,
      %sa_ptr: tensor<128x4x!tt.ptr<i8>, #blocked> {tt.contiguity = dense<[1, 4]> : tensor<2xi32>},
      %sb: tensor<128x4xi8, #linear_noncontig>,
      %acc: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %sa_blk = tt.load %sa_ptr : tensor<128x4x!tt.ptr<i8>, #blocked>
    %sa_lin = ttg.convert_layout %sa_blk : tensor<128x4xi8, #blocked> -> tensor<128x4xi8, #linear_noncontig>
    %d = ttpg.warp_group_dot_scaled %a scale %sa_lin, %b scale %sb, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem> * !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem> -> tensor<128x128xf32, #mma>, tensor<128x4xi8, #linear_noncontig>, tensor<128x4xi8, #linear_noncontig>
    tt.return %d : tensor<128x128xf32, #mma>
  }
}
