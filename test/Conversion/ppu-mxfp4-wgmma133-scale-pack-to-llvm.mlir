// RUN: triton-opt %s -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s

// Verify that MXFP4 (e2m1, scaleVecMode=2) 128B-K WGMMA-133 (k96 + k96 + k64)
// lowers to native m64n256 WGMMA ops using shared packed 32-bit scale words
// with byteId sequence (0, 6, 2) across the three chunks.

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4]], lane = [[8, 0], [0, 0], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [64, 0], [128, 0]], lane = [[8, 0], [16, 0], [1, 0], [2, 0], [4, 0]], warp = [[0, 0], [0, 0]], block = []}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 32], vecSize = 2}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 8}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @mxfp4_wgmma133_n256_shared_scale_words
  // Verify the 3 WGMMA-133 chunks (k=96, k=96, k=64) all use native m64n256,
  // reuse the exact same pre-packed 32-bit A-scale words (AW0, AW1) and
  // column-major B-scale words (BW0_0..7, BW1_0..7), and pass hardware
  // byteIds (0, 6, 2) to both A and B scale control operands.
  // CHECK: nvvm.wgmma.fence.aligned
  // CHECK: [[ABID0:%[0-9]+]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: [[BBID0:%[0-9]+]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
  // CHECK: ppug.wgmma_scaled %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, [[AW0:%[0-9]+]], [[AW1:%[0-9]+]], [[ABID0]], %{{[0-9]+}}, [[BW0_0:%[0-9]+]], [[BW0_1:%[0-9]+]], [[BW0_2:%[0-9]+]], [[BW0_3:%[0-9]+]], [[BW0_4:%[0-9]+]], [[BW0_5:%[0-9]+]], [[BW0_6:%[0-9]+]], [[BW0_7:%[0-9]+]], [[BW1_0:%[0-9]+]], [[BW1_1:%[0-9]+]], [[BW1_2:%[0-9]+]], [[BW1_3:%[0-9]+]], [[BW1_4:%[0-9]+]], [[BW1_5:%[0-9]+]], [[BW1_6:%[0-9]+]], [[BW1_7:%[0-9]+]], [[BBID0]], %{{[0-9]+}} {eltTypeA = 8 : i32, eltTypeB = 8 : i32, eltTypeC = 7 : i32, isWgmma133, k = 96 : i32, layoutA = 0 : i32, layoutB = 1 : i32, m = 64 : i32, n = 256 : i32
  // CHECK: [[ABID6:%[0-9]+]] = llvm.mlir.constant(6 : i32) : i32
  // CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: [[BBID6:%[0-9]+]] = llvm.mlir.constant(6 : i32) : i32
  // CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
  // CHECK: ppug.wgmma_scaled %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, [[AW0]], [[AW1]], [[ABID6]], %{{[0-9]+}}, [[BW0_0]], [[BW0_1]], [[BW0_2]], [[BW0_3]], [[BW0_4]], [[BW0_5]], [[BW0_6]], [[BW0_7]], [[BW1_0]], [[BW1_1]], [[BW1_2]], [[BW1_3]], [[BW1_4]], [[BW1_5]], [[BW1_6]], [[BW1_7]], [[BBID6]], %{{[0-9]+}} {eltTypeA = 8 : i32, eltTypeB = 8 : i32, eltTypeC = 7 : i32, isWgmma133, k = 96 : i32, layoutA = 0 : i32, layoutB = 1 : i32, m = 64 : i32, n = 256 : i32
  // CHECK: [[ABID2:%[0-9]+]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: [[BBID2:%[0-9]+]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK-NEXT: llvm.mlir.constant(0 : i32) : i32
  // CHECK: ppug.wgmma_scaled %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, [[AW1]], [[ABID2]], %{{[0-9]+}}, [[BW1_0]], [[BW1_1]], [[BW1_2]], [[BW1_3]], [[BW1_4]], [[BW1_5]], [[BW1_6]], [[BW1_7]], [[BBID2]], %{{[0-9]+}} {eltTypeA = 8 : i32, eltTypeB = 8 : i32, eltTypeC = 7 : i32, isWgmma133, k = 64 : i32, layoutA = 0 : i32, layoutB = 1 : i32, m = 64 : i32, n = 256 : i32
  tt.func public @mxfp4_wgmma133_n256_shared_scale_words(
      %a: !ttg.memdesc<64x128xi8, #shared1, #smem>,
      %a_scale: tensor<64x8xi8, #linear>,
      %b: !ttg.memdesc<128x256xi8, #shared, #smem>,
      %b_scale: tensor<256x8xi8, #linear1>,
      %acc: tensor<64x256xf32, #mma>) {
    %0 = ttpg.warp_group_dot_scaled %a scale %a_scale, %b scale %b_scale, %acc, lhs = e2m1 rhs = e2m1
      : !ttg.memdesc<64x128xi8, #shared1, #smem> * !ttg.memdesc<128x256xi8, #shared, #smem>
      -> tensor<64x256xf32, #mma>, tensor<64x8xi8, #linear>, tensor<256x8xi8, #linear1>
    %1 = ttpg.warp_group_dot_wait %0 {pendings = 0 : i32} : tensor<64x256xf32, #mma>
    tt.return
  }
}
