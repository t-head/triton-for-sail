// RUN: triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s
// RUN: triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=LLVM

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @read_only_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0 {read}
  tt.func @read_only_tma_store_wait() {
    ttpg.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }

  // CHECK-LABEL: llvm.func @full_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0{{$}}
  tt.func @full_tma_store_wait() {
    ttpg.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu_ldmatrix_additive_strides
  // LLVM-LABEL: llvm.func @ppu_ldmatrix_additive_strides
  // LLVM-NOT: llvm.ptrtoint
  // LLVM: llvm.inline_asm {{.*}} : (!llvm.ptr<3>)
  tt.func @ppu_ldmatrix_additive_strides(%src: !ttg.memdesc<64x128xf16, #shared, #smem>, %dst: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>) {
    // CHECK: [[OFFSET0:%.*]] = llvm.add [[BASE:%.*]],
    // CHECK: llvm.getelementptr {{.*}}[[OFFSET0]]
    // CHECK: ppug.ppu_ldmatrix
    // CHECK: [[OFFSET1:%.*]] = llvm.add [[BASE]],
    // CHECK: llvm.getelementptr {{.*}}[[OFFSET1]]
    // CHECK: ppug.ppu_ldmatrix
    %0 = ttg.local_load %src : !ttg.memdesc<64x128xf16, #shared, #smem> -> tensor<64x128xf16, #dot_a>
    ttg.local_store %0, %dst : tensor<64x128xf16, #dot_a> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    tt.return
  }
}
