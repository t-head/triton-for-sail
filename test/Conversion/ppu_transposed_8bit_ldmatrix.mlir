// RUN: triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_wgmma_fp8_transposed_op_a
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_wgmma_fp8_transposed_op_a(%src: !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v2 = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16], vecSize = 2}>
#shared_b_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0015_mma_v2_fp8_transposed_op_b
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0015_mma_v2_fp8_transposed_op_b(%src: !ttg.memdesc<32x64xf8E4M3FN, #shared_b_trans, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<32x64xf8E4M3FN, #shared_b_trans, #smem, mutable> -> tensor<32x64xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v2, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3_i8_transposed_op_a
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_mma_v3_i8_transposed_op_a(%src: !ttg.memdesc<64x32xi8, #shared_a_trans, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x32xi8, #shared_a_trans, #smem, mutable> -> tensor<64x32xi8, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_nt = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_wgmma_fp8_nontransposed_skips_prmt
  // CHECK-NOT: ppu.prmt.b32
  tt.func @ppu0017_wgmma_fp8_nontransposed_skips_prmt(%src: !ttg.memdesc<64x64xf8E4M3FN, #shared_nt, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xf8E4M3FN, #shared_nt, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v3n8 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8], vecSize = 2}>
#shared_b_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3n8_op_b_skips_trans8b
  // CHECK-NOT: ppu.prmt.b32
  tt.func @ppu0017_mma_v3n8_op_b_skips_trans8b(%src: !ttg.memdesc<32x32xf8E4M3FN, #shared_b_trans, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<32x32xf8E4M3FN, #shared_b_trans, #smem, mutable> -> tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3n8, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_wgmma_fp8_transposed_subslice
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_wgmma_fp8_transposed_subslice(%src: !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable>) {
    %sub = ttg.memdesc_subslice %src[64, 0] : !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable, 128x64>
    %0 = ttg.local_load %sub : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable, 128x64> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    tt.return
  }
}
