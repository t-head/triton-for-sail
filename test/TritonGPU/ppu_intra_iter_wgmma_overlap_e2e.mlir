// RUN: triton-opt %s -split-input-file -tritongpu-pipeline -tritongpu-remove-layout-conversions -tritongpu-reorder-instructions -allocate-shared-memory-ppu=compute-capability=90 -test-print-membar | FileCheck %s

// End-to-end regression tests for PR #250 across post-pipeline passes
// (RemoveLayoutConversions, ReorderInstructions, and MembarAnalysis).

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_row = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_p = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // P0-1: RemoveLayoutConversions must preserve unused #dot_a liveness-pin
  // operands on ttpg.warp_group_dot_wait (never replacing %vr0 with %a_blk).
  // CHECK-LABEL: tt.func @preserve_dot_a_pin_across_remove_layout_conversions
  // CHECK: scf.for
  // CHECK:   %[[VR0:.*]] = ttg.convert_layout {{.*}} -> tensor<64x64xf8E4M3FN, #ttg.dot_op<
  // CHECK-NOT: ttg.convert_layout
  // CHECK:   %[[D0:.*]] = ttpg.warp_group_dot %[[VR0]],
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D0]], {{.*}}, %[[VR0]] {pendings = 0 : i32}
  tt.func @preserve_dot_a_pin_across_remove_layout_conversions(
      %ptrs: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>,
      %a1: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %a_blk = tt.load %ptrs : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
      %vr0 = ttg.convert_layout %a_blk : tensor<64x64xf8E4M3FN, #blocked_a> -> tensor<64x64xf8E4M3FN, #dot_a>
      %d0 = ttpg.warp_group_dot %vr0, %b0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %a1, %b1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %sum = arith.addf %d0, %d1 : tensor<64x16xf32, #mma>
      tt.store %out, %sum : tensor<64x16x!tt.ptr<f32>, #mma>
    }
    tt.return
  }

  // P1-1: ReorderInstructions must NOT hoist %pm2 = local_alloc %p2 above
  // warp_group_dot_wait (which would defeat the depth-2 loop-local SMEM cap).
  // CHECK-LABEL: tt.func @reorder_preserves_local_alloc_after_dot_wait
  // CHECK: scf.for
  // CHECK:   ttg.local_alloc {{.*}} {allocation.offset = 0 : i32}
  // CHECK:   ttg.local_alloc {{.*}} {allocation.offset = 1024 : i32}
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK:   ttg.local_alloc {{.*}} {allocation.offset = 0 : i32}
  // CHECK:   ttpg.warp_group_dot
  tt.func @reorder_preserves_local_alloc_after_dot_wait(
      %a0: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %a1: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %a2: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %in0: tensor<64x16xf32, #blocked_p>,
      %in1: tensor<64x16xf32, #blocked_p>,
      %in2: tensor<64x16xf32, #blocked_p>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %p0 = arith.truncf %in0 : tensor<64x16xf32, #blocked_p> to tensor<64x16xf8E4M3FN, #blocked_p>
      %p1 = arith.truncf %in1 : tensor<64x16xf32, #blocked_p> to tensor<64x16xf8E4M3FN, #blocked_p>
      %p2 = arith.truncf %in2 : tensor<64x16xf32, #blocked_p> to tensor<64x16xf8E4M3FN, #blocked_p>
      %pm0 = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %d0 = ttpg.warp_group_dot %a0, %pm0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %pm1 = ttg.local_alloc %p1 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %d1 = ttpg.warp_group_dot %a1, %pm1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %pm2 = ttg.local_alloc %p2 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %d2 = ttpg.warp_group_dot %a2, %pm2, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %s01 = arith.addf %d0, %d1 : tensor<64x16xf32, #mma>
      %s012 = arith.addf %s01, %d2 : tensor<64x16xf32, #mma>
      tt.store %out, %s012 : tensor<64x16x!tt.ptr<f32>, #mma>
    }
    tt.return
  }
}

// -----

#mma8 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_row8 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col8 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#blocked_p8 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // P0-2: On 8-warp (2-WarpGroup) CTAs, when a bar.sync occurs between %d0
  // (reading %buf0) and its sunk wait (due to local_store %buf1 + %d1),
  // MembarAnalysis must still insert ttg.local_barrier AFTER warp_group_dot_wait
  // and BEFORE local_store overwrites %buf0.
  // CHECK-LABEL: tt.func @multi_wg_barrier_after_sunk_wait_before_smem_clobber
  // CHECK: %[[BUF0:[^ ]*]] = ttg.local_alloc {allocation.offset = 0 : i32}
  // CHECK: %[[BUF1:[^ ]*]] = ttg.local_alloc {allocation.offset = 1024 : i32}
  // CHECK: scf.for
  // CHECK:   %[[D0:.*]] = ttpg.warp_group_dot {{.*}}, %[[BUF0]],
  // CHECK:   ttg.local_store {{.*}}, %[[BUF1]] :
  // CHECK:   ttg.local_barrier
  // CHECK:   %[[D1:.*]] = ttpg.warp_group_dot {{.*}}, %[[BUF1]],
  // CHECK:   ttpg.warp_group_dot_wait %[[D0]], {{.*}}%[[BUF0]] {pendings = 1 : i32}
  // CHECK:   ttg.local_barrier
  // CHECK:   ttg.local_store {{.*}}, %[[BUF0]] :
  tt.func @multi_wg_barrier_after_sunk_wait_before_smem_clobber(
      %a0: !ttg.memdesc<128x64xf8E4M3FN, #shared_row8, #smem>,
      %a1: !ttg.memdesc<128x64xf8E4M3FN, #shared_row8, #smem>,
      %v0: tensor<64x16xf8E4M3FN, #blocked_p8>,
      %v1: tensor<64x16xf8E4M3FN, #blocked_p8>,
      %out: tensor<128x16x!tt.ptr<f32>, #mma8>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #mma8>
    %buf0 = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col8, #smem, mutable>
    %buf1 = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col8, #smem, mutable>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %d0 = ttpg.warp_group_dot %a0, %buf0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<128x64xf8E4M3FN, #shared_row8, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col8, #smem, mutable> -> tensor<128x16xf32, #mma8>
      ttg.local_store %v1, %buf1 : tensor<64x16xf8E4M3FN, #blocked_p8> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col8, #smem, mutable>
      %d1 = ttpg.warp_group_dot %a1, %buf1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<128x64xf8E4M3FN, #shared_row8, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col8, #smem, mutable> -> tensor<128x16xf32, #mma8>
      ttg.local_store %v0, %buf0 : tensor<64x16xf8E4M3FN, #blocked_p8> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col8, #smem, mutable>
      %sum = arith.addf %d0, %d1 : tensor<128x16xf32, #mma8>
      tt.store %out, %sum : tensor<128x16x!tt.ptr<f32>, #mma8>
    }
    tt.return
  }
}
