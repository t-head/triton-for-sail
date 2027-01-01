// RUN: triton-opt %s -split-input-file -tritonppugpu-reorder-instructions | FileCheck %s

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 32, 16], vecSize = 2}>
#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 256, 16], vecSize = 2}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Positive: multi-buffered TMA targeting writeIdx (!= readIdx) is hoisted
  // right after warp_group_dot_wait(0), BEFORE the trailing async PV dot.
  // CHECK-LABEL: @hoist_tma_after_wait0
  // CHECK: scf.for
  // CHECK: ttpg.wait_barrier
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttpg.warp_group_dot_wait
  // CHECK: tt.load
  // CHECK: ttpg.barrier_expect
  // CHECK: ttpg.async_tma_copy_global_to_local
  // CHECK: ttpg.warp_group_dot
  tt.func @hoist_tma_after_wait0(
      %q: !ttg.memdesc<64x512xbf16, #shared, #smem>,
      %desc: !tt.tensordesc<64x512xbf16, #shared>,
      %pt: !tt.ptr<i32>,
      %p_op: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 2}>>,
      %ub: i32) -> tensor<64x512xf32, #mma1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %true = arith.constant true
    %z0 = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %z1 = arith.constant dense<0.0> : tensor<64x512xf32, #mma1>
    %k_buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x512xbf16, #shared, #smem, mutable>
    %bar_buf = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared_bar, #smem, mutable>
    %res:2 = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %z1, %read_idx = %c0) -> (tensor<64x512xf32, #mma1>, i32) : i32 {
      %write_idx = arith.xori %read_idx, %c1 : i32
      %bar_r = ttg.memdesc_index %bar_buf[%read_idx] : !ttg.memdesc<2x1xi64, #shared_bar, #smem, mutable> -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      ttpg.wait_barrier %bar_r, %c0 : !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      %k_r = ttg.memdesc_index %k_buf[%read_idx] : !ttg.memdesc<2x64x512xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x512xbf16, #shared, #smem, mutable>
      %k_rt = ttg.memdesc_trans %k_r {order = array<i32: 1, 0>} : !ttg.memdesc<64x512xbf16, #shared, #smem, mutable> -> !ttg.memdesc<512x64xbf16, #shared_t, #smem, mutable>
      %qk = ttpg.warp_group_dot %q, %k_rt, %z0 {inputPrecision = 0 : i32, isAsync = true} : !ttg.memdesc<64x512xbf16, #shared, #smem> * !ttg.memdesc<512x64xbf16, #shared_t, #smem, mutable> -> tensor<64x64xf32, #mma>
      %w:2 = ttpg.warp_group_dot_wait %qk, %acc {pendings = 0 : i32} : tensor<64x64xf32, #mma>, tensor<64x512xf32, #mma1>
      %pv = ttpg.warp_group_dot %p_op, %k_r, %w#1 {inputPrecision = 0 : i32, isAsync = true} : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 2}>> * !ttg.memdesc<64x512xbf16, #shared, #smem, mutable> -> tensor<64x512xf32, #mma1>
      %pt_p = tt.addptr %pt, %i : !tt.ptr<i32>, i32
      %pg = tt.load %pt_p : !tt.ptr<i32>
      %row = arith.muli %pg, %c64 : i32
      %bar_w = ttg.memdesc_index %bar_buf[%write_idx] : !ttg.memdesc<2x1xi64, #shared_bar, #smem, mutable> -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      ttpg.barrier_expect %bar_w, 65536, %true : !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      %k_w = ttg.memdesc_index %k_buf[%write_idx] : !ttg.memdesc<2x64x512xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x512xbf16, #shared, #smem, mutable>
      ttpg.async_tma_copy_global_to_local %desc[%row, %c0] %k_w, %bar_w, %true : !tt.tensordesc<64x512xbf16, #shared>, !ttg.memdesc<1xi64, #shared_bar, #smem, mutable> -> !ttg.memdesc<64x512xbf16, #shared, #smem, mutable>
      scf.yield %pv, %write_idx : tensor<64x512xf32, #mma1>, i32
    }
    tt.return %res#0 : tensor<64x512xf32, #mma1>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 32, 16], vecSize = 2}>
#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 2], instrShape = [16, 256, 16], vecSize = 2}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: when TMA writes the same stage index as WaitBarrier (read_idx),
  // it must NOT be hoisted before the trailing PV dot.
  // CHECK-LABEL: @no_hoist_same_stage_idx
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot_wait
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttpg.barrier_expect
  // CHECK: ttpg.async_tma_copy_global_to_local
  tt.func @no_hoist_same_stage_idx(
      %q: !ttg.memdesc<64x512xbf16, #shared, #smem>,
      %desc: !tt.tensordesc<64x512xbf16, #shared>,
      %p_op: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 2}>>,
      %ub: i32) -> tensor<64x512xf32, #mma1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %z0 = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %z1 = arith.constant dense<0.0> : tensor<64x512xf32, #mma1>
    %k_buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x512xbf16, #shared, #smem, mutable>
    %bar_buf = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared_bar, #smem, mutable>
    %res = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %z1) -> tensor<64x512xf32, #mma1> : i32 {
      %bar_r = ttg.memdesc_index %bar_buf[%c0] : !ttg.memdesc<2x1xi64, #shared_bar, #smem, mutable> -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      ttpg.wait_barrier %bar_r, %c0 : !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      %k_r = ttg.memdesc_index %k_buf[%c0] : !ttg.memdesc<2x64x512xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x512xbf16, #shared, #smem, mutable>
      %k_rt = ttg.memdesc_trans %k_r {order = array<i32: 1, 0>} : !ttg.memdesc<64x512xbf16, #shared, #smem, mutable> -> !ttg.memdesc<512x64xbf16, #shared_t, #smem, mutable>
      %qk = ttpg.warp_group_dot %q, %k_rt, %z0 {inputPrecision = 0 : i32, isAsync = true} : !ttg.memdesc<64x512xbf16, #shared, #smem> * !ttg.memdesc<512x64xbf16, #shared_t, #smem, mutable> -> tensor<64x64xf32, #mma>
      %w:2 = ttpg.warp_group_dot_wait %qk, %acc {pendings = 0 : i32} : tensor<64x64xf32, #mma>, tensor<64x512xf32, #mma1>
      %pv = ttpg.warp_group_dot %p_op, %k_r, %w#1 {inputPrecision = 0 : i32, isAsync = true} : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 2}>> * !ttg.memdesc<64x512xbf16, #shared, #smem, mutable> -> tensor<64x512xf32, #mma1>
      ttpg.barrier_expect %bar_r, 65536, %true : !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
      ttpg.async_tma_copy_global_to_local %desc[%i, %c0] %k_r, %bar_r, %true : !tt.tensordesc<64x512xbf16, #shared>, !ttg.memdesc<1xi64, #shared_bar, #smem, mutable> -> !ttg.memdesc<64x512xbf16, #shared, #smem, mutable>
      scf.yield %pv : tensor<64x512xf32, #mma1>
    }
    tt.return %res : tensor<64x512xf32, #mma1>
  }
}
