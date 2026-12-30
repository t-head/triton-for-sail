// RUN: triton-opt %s -triton-ppu-early-async-copy -allocate-shared-memory-ppu=compute-capability=90 -test-print-membar | FileCheck %s

// Regression test (PR #251 P0-1):
// On multi-WarpGroup CTAs (num-warps = 8), warp_group_dot_wait only
// synchronizes within a single WarpGroup (4 warps). Hoisting async_copy into
// the window between an async warp_group_dot (%pv0 reading %p0) and its
// warp_group_dot_wait causes MembarAnalysis to insert a local_barrier before
// async_copy and call blockInfo->sync(), wiping %p0's read interval while %pv0
// is still in flight — omitting the CTA local_barrier between %pv0_w and the
// subsequent %p1 = local_alloc that reuses %p0's SMEM offset!
//
// Safe invariant: a CTA ttg.local_barrier MUST separate %pv0_w from %p1.

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#blocked_kv = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked_p = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @multi_wg_preserve_cta_barrier_after_dot_wait
  // CHECK: scf.for
  // CHECK:   %[[P0:.*]] = ttg.local_alloc %arg2 {allocation.offset = [[OFF:[0-9]+]] : i32}
  // CHECK:   %[[PV0:.*]] = ttpg.warp_group_dot {{.*}}, %[[P0]],
  // CHECK:   ttpg.warp_group_dot_wait %[[PV0]], %[[P0]] {pendings = 0 : i32}
  // CHECK:   ttg.local_barrier
  // CHECK:   ttg.local_alloc %arg3 {allocation.offset = [[OFF]] : i32}
  tt.func @multi_wg_preserve_cta_barrier_after_dot_wait(
      %kv0_ptr: tensor<128x64x!tt.ptr<f8E4M3FN>, #blocked_kv> {tt.contiguity = 16 : i32, tt.divisibility = 16 : i32},
      %kv1_ptr: tensor<128x64x!tt.ptr<f8E4M3FN>, #blocked_kv> {tt.contiguity = 16 : i32, tt.divisibility = 16 : i32},
      %p0_reg: tensor<64x16xf8E4M3FN, #blocked_p>,
      %p1_reg: tensor<64x16xf8E4M3FN, #blocked_p>,
      %init_tok: !ttg.async.token, %n: i32)
      -> (tensor<128x16xf32, #mma>, tensor<128x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<128x16xf32, #mma>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x64xf8E4M3FN, #shared_t, #smem, mutable>
    %kv1_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x64xf8E4M3FN, #shared_t, #smem, mutable>
    %res:7 = scf.for %iv = %c0 to %n step %c1 iter_args(
        %acc0 = %z, %acc1 = %z, %idx = %c0,
        %t0_0 = %init_tok, %t0_1 = %init_tok,
        %t1_0 = %init_tok, %t1_1 = %init_tok)
        -> (tensor<128x16xf32, #mma>, tensor<128x16xf32, #mma>, i32,
            !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %p0 = ttg.local_alloc %p0_reg : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem>
      %w = ttg.async_wait %t0_0, %t1_0 {num = 2 : i32}
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x128x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv0_r = ttg.local_load %kv0_v token %w : !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<128x64xf8E4M3FN, #dot_a>
      %pv0 = ttpg.warp_group_dot %kv0_r, %p0, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<128x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem> -> tensor<128x16xf32, #mma>
      %pv0_w:2 = ttpg.warp_group_dot_wait %pv0, %p0 {pendings = 0 : i32} : tensor<128x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem>
      %p1 = ttg.local_alloc %p1_reg : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem>
      %kv1_v = ttg.memdesc_index %kv1_alloc[%idx] : !ttg.memdesc<2x128x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv1_r = ttg.local_load %kv1_v token %w : !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<128x64xf8E4M3FN, #dot_a>
      %pv1 = ttpg.warp_group_dot %kv1_r, %p1, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<128x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem> -> tensor<128x16xf32, #mma>
      %pv1_w:2 = ttpg.warp_group_dot_wait %pv1, %p1 {pendings = 0 : i32} : tensor<128x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem>
      %nidx = arith.xori %idx, %c1 : i32
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x128x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv0 = ttg.async_copy_global_to_local %kv0_ptr, %kv0_i : tensor<128x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <128x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv0 = ttg.async_commit_group tokens %cp_kv0
      %kv1_i = ttg.memdesc_index %kv1_alloc[%nidx] : !ttg.memdesc<2x128x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv1 = ttg.async_copy_global_to_local %kv1_ptr, %kv1_i : tensor<128x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <128x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv1 = ttg.async_commit_group tokens %cp_kv1
      scf.yield %pv0_w#0, %pv1_w#0, %nidx, %t0_1, %g_kv0, %t1_1, %g_kv1 : tensor<128x16xf32, #mma>, tensor<128x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0, %res#1 : tensor<128x16xf32, #mma>, tensor<128x16xf32, #mma>
  }
}
