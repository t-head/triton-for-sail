// RUN: triton-opt %s -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts > %t.mlir
// RUN: sed -E 's/ = (nvvm\.read\.ptx\.sreg\.tid\.x|ttg\.warp_id)[[:space:]].*$/ = llvm.mlir.constant(0 : i32) : i32/' %t.mlir | triton-opt -convert-ppu-gpu-to-llvm -canonicalize | mlir-translate --mlir-to-llvmir | opt -passes=instcombine -S | FileCheck %s

// Inspect the addresses for warp 0, lane 0. The kernel itself is not executed.
// The second load must stay on the XOR path: the register offset and the
// subslice origin both have the 32-byte bit set.
// CHECK-LABEL: define{{.*}} @ldmatrix_subslice(
// CHECK: asm sideeffect "ppu.ldmatrix.{{[^"]*}}"{{.*}} @global_smem, i64 32)
// CHECK-NOT: asm sideeffect "ppu.ldmatrix.
// CHECK: asm sideeffect "ppu.ldmatrix.{{[^"]*}}"{{.*}} @global_smem, i64 1024)
// CHECK-NOT: asm sideeffect "ppu.ldmatrix.

#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 4, order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ldmatrix_subslice(%dst: !ttg.memdesc<32x16xf16, #shared, #smem, mutable>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_subslice %src [0, 16] : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32>
    %value = ttg.local_load %view : !ttg.memdesc<32x16xf16, #shared, #smem, mutable, 32x32> -> tensor<32x16xf16, #dot_a>
    ttg.local_store %value, %dst : tensor<32x16xf16, #dot_a> -> !ttg.memdesc<32x16xf16, #shared, #smem, mutable>
    tt.return
  }
}
