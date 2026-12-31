// RUN: triton-opt %s -split-input-file --triton-ppu-gpu-fence-insertion | FileCheck %s

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (a) Two already-adjacent local_allocs share a single fence_async_shared.
  // CHECK-LABEL: tt.func public @adjacent_allocs_share_fence
  // CHECK: ttg.local_alloc
  // CHECK: ttg.local_alloc
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: ttpg.warp_group_dot
  tt.func public @adjacent_allocs_share_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %b0 = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
    %b1 = ttg.local_alloc %p1 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
    %d0 = ttpg.warp_group_dot %a0, %b0, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
    %d1 = ttpg.warp_group_dot %a1, %b1, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
    tt.return %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_row = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (b) Multi-use MemDescViewTrait view with two local_stores: the second
  // local_store through the shared view invalidates the first fence and forces
  // a second fence before dot1.
  // CHECK-LABEL: tt.func public @multi_use_view_local_stores_require_fence
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  tt.func public @multi_use_view_local_stores_require_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<16x64xf8E4M3FN, #shared_row, #smem, mutable>
    %view = ttg.memdesc_trans %buf {order = array<i32: 1, 0>} : !ttg.memdesc<16x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem, mutable>
    ttg.local_store %p0, %view : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem, mutable>
    %d0 = ttpg.warp_group_dot %a0, %view, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem, mutable> -> tensor<64x16xf32, #mma>
    ttg.local_store %p1, %view : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem, mutable>
    %d1 = ttpg.warp_group_dot %a1, %view, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem, mutable> -> tensor<64x16xf32, #mma>
    tt.return %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (c) Multiple local_stores to the same mutable alloc: a later store between
  // fence0 and dot1 still forces a fence before dot1.
  // CHECK-LABEL: tt.func public @mutable_alloc_resync_after_second_store
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  tt.func public @mutable_alloc_resync_after_second_store(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d0 = ttpg.warp_group_dot %a0, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    ttg.local_store %p1, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d1 = ttpg.warp_group_dot %a1, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    tt.return %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (d) Intervening local_store inside scf.if forces a new fence before dot1,
  // and an scf.if yielding a memdesc from local_allocs also gets fenced.
  // CHECK-LABEL: tt.func public @scf_if_nested_store_and_memdesc_result
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: scf.if
  // CHECK:   ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: scf.if
  // CHECK:   ttg.local_alloc
  // CHECK: else
  // CHECK:   ttg.local_alloc
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  tt.func public @scf_if_nested_store_and_memdesc_result(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>,
      %cond: i1) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d0 = ttpg.warp_group_dot %a0, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    scf.if %cond {
      ttg.local_store %p1, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    }
    %d1 = ttpg.warp_group_dot %a1, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    %sel = scf.if %cond -> (!ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>) {
      %t0 = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
      scf.yield %t0 : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
    } else {
      %t1 = ttg.local_alloc %p1 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
      scf.yield %t1 : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
    }
    %d2 = ttpg.warp_group_dot %a0, %sel, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
    tt.return %d0, %d1, %d2 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (e) Stronger cluster-scope fence (bCluster = true) covers a CTA-scope dot
  // needing bCluster = false.
  // CHECK-LABEL: tt.func public @bcluster_fence_covers_cta_dot
  // CHECK: ttg.local_alloc
  // CHECK: ttpg.fence_async_shared {bCluster = true}
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: ttpg.warp_group_dot
  tt.func public @bcluster_fence_covers_cta_dot(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>) -> tensor<64x16xf32, #mma> {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %b0 = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
    ttpg.fence_async_shared {bCluster = true}
    %d0 = ttpg.warp_group_dot %a0, %b0, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
    tt.return %d0 : tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (f) Loop-invariant local_alloc hoists a single fence out of the loop and
  // deduplicates across multiple dots inside the loop.
  // CHECK-LABEL: tt.func public @loop_invariant_alloc_hoists_and_dedups_fence
  // CHECK: ttg.local_alloc
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK-NEXT: scf.for
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK:   ttpg.warp_group_dot
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK:   ttpg.warp_group_dot
  tt.func public @loop_invariant_alloc_hoists_and_dedups_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %b0 = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%c_0 = %zero, %c_1 = %zero)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) : i32 {
      %d0 = ttpg.warp_group_dot %a0, %b0, %c_0 {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %a1, %b0, %c_1 {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
      scf.yield %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
    }
    tt.return %res#0, %res#1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (g) Loop-carried scf.for iter_arg memdesc written by local_store inside
  // the loop must keep its fence inside the loop (not hoist it out).
  // CHECK-LABEL: tt.func public @loop_carried_iter_arg_store_stays_in_loop
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @loop_carried_iter_arg_store_stays_in_loop(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero, %cur = %buf)
        -> (tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>) : i32 {
      ttg.local_store %p0, %cur : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %cur, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0, %cur : tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @passthrough(
      %m: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>)
      -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> {
    tt.return %m : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
  }

  // (h) Stores through memdesc aliases returned by warp_group_dot_wait or
  // tt.call must be tracked so a subsequent dot on the original buffer gets a
  // fresh fence.
  // CHECK-LABEL: tt.func public @store_through_wait_alias_requires_fence
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  tt.func public @store_through_wait_alias_requires_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %alias = ttpg.warp_group_dot_wait %buf {pendings = 0 : i32} : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d0 = ttpg.warp_group_dot %a0, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    ttg.local_store %p1, %alias : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d1 = ttpg.warp_group_dot %a1, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    tt.return %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // CHECK-LABEL: tt.func public @store_through_call_alias_requires_fence
  // CHECK: tt.call @passthrough
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  tt.func public @store_through_call_alias_requires_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %p1: tensor<64x16xf8E4M3FN, #mma>) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %alias = tt.call @passthrough(%buf) : (!ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d0 = ttpg.warp_group_dot %a0, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    ttg.local_store %p1, %alias : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d1 = ttpg.warp_group_dot %a1, %buf, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    tt.return %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (i) A dot consuming a warp_group_dot_wait or warp_specialize memdesc result
  // traces back to the underlying buffer so in-loop local_stores keep the fence
  // inside the loop.
  // CHECK-LABEL: tt.func public @dot_on_wait_alias_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_wait_alias_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %waited = ttpg.warp_group_dot_wait %buf {pendings = 0 : i32} : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero)
        -> (tensor<64x16xf32, #mma>) : i32 {
      ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %waited, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }

  // CHECK-LABEL: tt.func public @dot_on_warp_specialize_alias_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_warp_specialize_alias_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %ws = ttg.warp_specialize()
    default {
      ttg.warp_yield %buf : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero)
        -> (tensor<64x16xf32, #mma>) : i32 {
      ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %ws, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }

  // The branch argument is not a capture. Looking it up in the empty
  // capture list would be out of bounds.
  // CHECK-LABEL: tt.func public @partition_branch_arg_requires_fence
  // CHECK: cf.br
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared
  // CHECK: ttpg.warp_group_dot
  tt.func public @partition_branch_arg_requires_fence() {
    ttg.warp_specialize()
    default {
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      cf.br ^join(%buf : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>)
    ^join(%alias: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>):
      %a = arith.constant dense<0.0> : tensor<64x64xf8E4M3FN, #dot_a>
      %b = arith.constant dense<0.0> : tensor<64x16xf8E4M3FN, #mma>
      %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
      ttg.local_store %b, %alias : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d = ttpg.warp_group_dot %a, %alias, %z {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // (j) Two hoisted dots over a function-argument memdesc share a single
  // immediately preceding fence instead of emitting back-to-back fences.
  // CHECK-LABEL: tt.func public @func_arg_memdesc_hoisted_dots_single_fence
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK-NEXT: scf.for
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK:   ttpg.warp_group_dot
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK:   ttpg.warp_group_dot
  tt.func public @func_arg_memdesc_hoisted_dots_single_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %a1: tensor<64x64xf8E4M3FN, #dot_a>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem>,
      %n: i32) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%c_0 = %zero, %c_1 = %zero)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) : i32 {
      %d0 = ttpg.warp_group_dot %a0, %b, %c_0 {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %a1, %b, %c_1 {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem> -> tensor<64x16xf32, #mma>
      scf.yield %d0, %d1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
    }
    tt.return %res#0, %res#1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "ppu:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @passthrough(%m: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> {
    tt.return %m : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
  }

  tt.func private @opaque_alias() -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
  tt.func private @stash(%m: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>)

  // (k) WGMMA reading a memdesc returned by a call alias of %buf must keep the
  // fence inside the loop between local_store and warp_group_dot.
  // CHECK-LABEL: tt.func public @dot_on_call_alias_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_call_alias_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %alias = tt.call @passthrough(%buf) : (!ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero)
        -> (tensor<64x16xf32, #mma>) : i32 {
      ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %alias, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }

  // (l) Even when an opaque call takes no memdesc argument, an in-loop
  // local_store cannot be ruled out as an alias, so the fence stays inside
  // the loop.
  // CHECK-LABEL: tt.func public @dot_on_opaque_call_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_opaque_call_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %alias = tt.call @opaque_alias() : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero)
        -> (tensor<64x16xf32, #mma>) : i32 {
      ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %alias, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }

  // (m) cf.br aliases %buf to %alias; in-loop local_store writes %alias while
  // warp_group_dot reads %buf, so the fence must stay inside the loop.
  // CHECK-LABEL: tt.func public @dot_on_cf_br_alias_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_cf_br_alias_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    cf.br ^bb1(%buf : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>)
  ^bb1(%alias: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>):
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero)
        -> (tensor<64x16xf32, #mma>) : i32 {
      ttg.local_store %p1, %alias : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %buf, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }

  // (n) When %buf escapes into an unknown call before the loop, an in-loop
  // write to another memdesc may alias %buf, so the fence stays in the loop.
  // CHECK-LABEL: tt.func public @dot_on_escaped_local_alloc_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.for
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_escaped_local_alloc_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    tt.call @stash(%buf) : (!ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>) -> ()
    %alias = tt.call @opaque_alias() : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero)
        -> (tensor<64x16xf32, #mma>) : i32 {
      ttg.local_store %p0, %alias : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %buf, %acc {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }

  // (o) Two dots on an opaque memdesc separated by a local_store must not
  // deduplicate the second dot's fence across the intervening SMEM write.
  // CHECK-LABEL: tt.func public @dot_on_opaque_call_intervening_store_no_dedup
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  // CHECK: ttg.local_store
  // CHECK: ttpg.fence_async_shared {bCluster = false}
  // CHECK: ttpg.warp_group_dot
  tt.func public @dot_on_opaque_call_intervening_store_no_dedup(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>) -> tensor<64x16xf32, #mma> {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %alias = tt.call @opaque_alias() : () -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d0 = ttpg.warp_group_dot %a0, %alias, %zero {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    ttg.local_store %p0, %buf : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %d1 = ttpg.warp_group_dot %a0, %alias, %d0 {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
    tt.return %d1 : tensor<64x16xf32, #mma>
  }

  // (p) scf.while forwarding %buf via scf.condition to %alias must not hoist
  // the fence out of scf.while past the in-loop local_store to %alias.
  // CHECK-LABEL: tt.func public @dot_on_scf_while_condition_alias_keeps_loop_fence
  // CHECK-NOT: ttpg.fence_async_shared
  // CHECK: scf.while
  // CHECK:   ttg.local_store
  // CHECK:   ttpg.fence_async_shared {bCluster = false}
  // CHECK:   ttpg.warp_group_dot
  tt.func public @dot_on_scf_while_condition_alias_keeps_loop_fence(
      %a0: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: tensor<64x16xf8E4M3FN, #mma>,
      %p1: tensor<64x16xf8E4M3FN, #mma>,
      %cond: i1) -> tensor<64x16xf32, #mma> {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #mma>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    %res:2 = scf.while (%acc = %zero) : (tensor<64x16xf32, #mma>) -> (tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>) {
      scf.condition(%cond) %acc, %buf : tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
    } do {
    ^bb0(%acc_body: tensor<64x16xf32, #mma>, %alias: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>):
      ttg.local_store %p1, %alias : tensor<64x16xf8E4M3FN, #mma> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>
      %d0 = ttpg.warp_group_dot %a0, %buf, %acc_body {maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma>
      scf.yield %d0 : tensor<64x16xf32, #mma>
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }
}
