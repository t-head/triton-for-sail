// RUN: triton-opt %s -tritongpu-pipeline=num-stages=2 | FileCheck %s

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 32, 16], vecSize = 2}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Two consecutive WarpGroupDotOps accumulating into the same register
  // (e.g., MLA Q_nope @ K_nope^T + Q_rope @ K_rope^T) should NOT insert an
  // intermediate warp_group_dot_wait(0) between them; only one wait(0) after
  // the second dot, threading the first dot SMEM operands through that wait.
  // CHECK-LABEL: @chained_acc_wgmma_single_wait
  // CHECK: scf.for
  // CHECK: %[[D0:.*]] = ttpg.warp_group_dot %{{.*}}, %{{.*}}, %{{.*}} {inputPrecision = 0 : i32, isAsync = true}
  // CHECK-NEXT: %[[D1:.*]] = ttpg.warp_group_dot %{{.*}}, %{{.*}}, %[[D0]] {inputPrecision = 0 : i32, isAsync = true}
  // CHECK-NEXT: ttpg.warp_group_dot_wait %[[D1]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {pendings = 0 : i32}
  tt.func @chained_acc_wgmma_single_wait(
      %qn: !ttg.memdesc<64x512xbf16, #shared, #smem>,
      %kn: !ttg.memdesc<512x64xbf16, #shared_t, #smem>,
      %qr: !ttg.memdesc<64x64xbf16, #shared, #smem>,
      %kr: !ttg.memdesc<64x64xbf16, #shared_t, #smem>,
      %out: !tt.ptr<f32>,
      %ub: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %res = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %z) -> tensor<64x64xf32, #mma> : i32 {
      %qk0 = ttpg.warp_group_dot %qn, %kn, %z {inputPrecision = 0 : i32, isAsync = false} : !ttg.memdesc<64x512xbf16, #shared, #smem> * !ttg.memdesc<512x64xbf16, #shared_t, #smem> -> tensor<64x64xf32, #mma>
      %qk1 = ttpg.warp_group_dot %qr, %kr, %qk0 {inputPrecision = 0 : i32, isAsync = false} : !ttg.memdesc<64x64xbf16, #shared, #smem> * !ttg.memdesc<64x64xbf16, #shared_t, #smem> -> tensor<64x64xf32, #mma>
      %sum = arith.addf %acc, %qk1 : tensor<64x64xf32, #mma>
      scf.yield %sum : tensor<64x64xf32, #mma>
    } {tt.num_stages = 2 : i32}
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %res : tensor<64x64x!tt.ptr<f32>, #mma>
    tt.return
  }
}
