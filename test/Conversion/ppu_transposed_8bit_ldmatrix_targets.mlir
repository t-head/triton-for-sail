// RUN: triton-opt %s -allocate-shared-memory-ppu=compute-capability=89 -convert-triton-gpu-to-llvm-ppu=compute-capability=89 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=CC89
// RUN: triton-opt %s -allocate-shared-memory-ppu=compute-capability=80 -convert-triton-gpu-to-llvm-ppu=compute-capability=80 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=CC80
// RUN: triton-opt %s -allocate-shared-memory-ppu=compute-capability=100 -convert-triton-gpu-to-llvm-ppu=compute-capability=100 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=CC100

#mma_v2 = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16], vecSize = 2}>
#shared_b_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // PPU0015 (cc = 89) lowers transposed 8-bit opIdx = 1 via ldmatrix.x4.trans +
  // exact prmt.b32 selectors (25632 / 30001) + complete 3-shuffle pairs.
  // CC80 must NOT emit is_gte_0015 m8n8.x4.trans.b16 / prmt.b32.
  // CC100 supports native ldmatrix.b8 and must NOT be preempted by prmt.b32.
  //
  // CC89-LABEL: llvm.func @ppu0015_mma_v2_fp8_transposed_op_b
  // CC89-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CC89-DAG: %[[C16:.*]] = llvm.mlir.constant(16 : i32) : i32
  // CC89-DAG: %[[SEL_EVEN:.*]] = llvm.mlir.constant(25632 : i32) : i32
  // CC89-DAG: %[[SEL_ODD:.*]] = llvm.mlir.constant(30001 : i32) : i32
  // CC89: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CC89: ppu.prmt.b32 {{.*}}, %[[SEL_EVEN]]
  // CC89: ppu.prmt.b32 {{.*}}, %[[SEL_ODD]]
  // CC89: ppu.prmt.b32 {{.*}}, %[[SEL_EVEN]]
  // CC89: ppu.prmt.b32 {{.*}}, %[[SEL_ODD]]
  // CC89: nvvm.shfl.sync bfly {{.*}}, %[[C16]]
  // CC89: nvvm.shfl.sync idx
  // CC89: nvvm.shfl.sync idx
  // CC89: nvvm.shfl.sync bfly {{.*}}, %[[C16]]
  // CC89: nvvm.shfl.sync idx
  // CC89: nvvm.shfl.sync idx
  // CC89: llvm.inline_asm {{.*}}mma.sync
  // CC89-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  //
  // CC80-LABEL: llvm.func @ppu0015_mma_v2_fp8_transposed_op_b
  // CC80-NOT: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CC80-NOT: ppu.prmt.b32
  //
  // CC100-LABEL: llvm.func @ppu0015_mma_v2_fp8_transposed_op_b
  // CC100-NOT: ppu.prmt.b32
  tt.func @ppu0015_mma_v2_fp8_transposed_op_b(
      %a: tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v2, kWidth = 4}>>,
      %out: tensor<16x64x!tt.ptr<f32>, #mma_v2>) {
    %b = ttg.local_alloc : () -> !ttg.memdesc<32x64xf8E4M3FN, #shared_b_trans, #smem, mutable>
    %b_reg = ttg.local_load %b : !ttg.memdesc<32x64xf8E4M3FN, #shared_b_trans, #smem, mutable> -> tensor<32x64xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v2, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<16x64xf32, #mma_v2>
    %dot = tt.dot %a, %b_reg, %zero {inputPrecision = 0 : i32} : tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v2, kWidth = 4}>> * tensor<32x64xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v2, kWidth = 4}>> -> tensor<16x64xf32, #mma_v2>
    tt.store %out, %dot : tensor<16x64x!tt.ptr<f32>, #mma_v2>
    tt.return
  }
}
