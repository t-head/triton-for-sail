// RUN: triton-opt %s -triton-ppu-early-async-copy | FileCheck %s

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_sc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked_kv = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_rs = #ttg.blocked<{sizePerThread = [1, 2, 4], threadsPerWarp = [4, 1, 8], warpsPerCTA = [4, 1, 1], order = [1, 2, 0]}>
#blocked_split = #ttg.blocked<{sizePerThread = [1, 4, 2], threadsPerWarp = [4, 8, 1], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#blocked_sc = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // 1. Multi-buffer loop: async_copy(sc) hoists before pv0, async_copy(kv0)
  // hoists after pv0's warp_group_dot_wait (so no async WGMMA is in flight at
  // the hoist point) and before pv1, async_copy(kv1) stays after pv1, and
  // async_wait {num = 3} + per-copy async_commit_group are preserved.
  // CHECK-LABEL: tt.func @multi_buffer_hoist_sc_and_kv0_before_pv1
  // CHECK: %[[SC_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32,
  // CHECK: %[[KV0_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN,
  // CHECK: %[[KV1_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN,
  // CHECK: scf.for
  // CHECK:   %[[W:.*]] = ttg.async_wait {{.*}} {num = 3 : i32}
  // CHECK:   ttg.local_load {{.*}} token %[[W]] : !ttg.memdesc<64xf32,
  // CHECK:   %[[SC_NEXT:.*]] = ttg.memdesc_index %[[SC_ALLOC]][
  // CHECK:   %[[CP_SC:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[SC_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_SC]]
  // CHECK:   %[[PV0:.*]] = ttpg.warp_group_dot {{.*}} {inputPrecision = 0 : i32, isAsync = true
  // CHECK:   ttpg.warp_group_dot_wait %[[PV0]]
  // CHECK:   %[[KV0_NEXT:.*]] = ttg.memdesc_index %[[KV0_ALLOC]][
  // CHECK:   %[[CP_KV0:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[KV0_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_KV0]]
  // CHECK:   %[[PV1:.*]] = ttpg.warp_group_dot {{.*}} {inputPrecision = 0 : i32, isAsync = true
  // CHECK:   ttpg.warp_group_dot_wait %[[PV1]]
  // CHECK:   %[[KV1_NEXT:.*]] = ttg.memdesc_index %[[KV1_ALLOC]][
  // CHECK:   %[[CP_KV1:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[KV1_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_KV1]]
  // CHECK:   scf.yield
  tt.func @multi_buffer_hoist_sc_and_kv0_before_pv1(
      %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>, %kv0_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %kv1_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %p1: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %init_tok: !ttg.async.token, %n: i32)
      -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %off_sc = arith.constant dense<64> : tensor<64xi32, #blocked_sc>
    %off_kv = arith.constant dense<4096> : tensor<64x64xi32, #blocked_kv>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %kv1_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %res:9 = scf.for %iv = %c0 to %n step %c1 iter_args(
        %acc0 = %z, %acc1 = %z, %idx = %c0, %t_kv0_0 = %init_tok, %t_kv0_1 = %init_tok,
        %t_kv1_0 = %init_tok, %t_kv1_1 = %init_tok, %t_sc_0 = %init_tok, %t_sc_1 = %init_tok)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %w = ttg.async_wait %t_kv0_0, %t_kv1_0, %t_sc_0 {num = 3 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %sc_use = arith.addf %sc_val, %sc_val : tensor<64xf32, #blocked_sc>
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv0_r = ttg.local_load %kv0_v token %w : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %pv0 = ttpg.warp_group_dot %kv0_r, %p0, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w:2 = ttpg.warp_group_dot_wait %pv0, %p0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %kv1_v = ttg.memdesc_index %kv1_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv1_r = ttg.local_load %kv1_v token %w : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %pv1 = ttpg.warp_group_dot %kv1_r, %p1, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv1_w:2 = ttpg.warp_group_dot_wait %pv1, %p1 {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %nidx = arith.xori %idx, %c1 : i32
      %kv0_p = tt.addptr %kv0_ptr, %off_kv : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv0 = ttg.async_copy_global_to_local %kv0_p, %kv0_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv0 = ttg.async_commit_group tokens %cp_kv0
      %kv1_p = tt.addptr %kv1_ptr, %off_kv : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
      %kv1_i = ttg.memdesc_index %kv1_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv1 = ttg.async_copy_global_to_local %kv1_p, %kv1_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv1 = ttg.async_commit_group tokens %cp_kv1
      %sc_p = tt.addptr %sc_ptr, %off_sc : tensor<64x!tt.ptr<f32>, #blocked_sc>, tensor<64xi32, #blocked_sc>
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp_sc = ttg.async_copy_global_to_local %sc_p, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g_sc = ttg.async_commit_group tokens %cp_sc
      scf.yield %pv0_w#0, %pv1_w#0, %nidx, %t_kv0_1, %g_kv0, %t_kv1_1, %g_kv1, %t_sc_1, %g_sc : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0, %res#1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // 2. Shared indirect index tt.load is hoisted once before earliest async_copy.
  // CHECK-LABEL: tt.func @hoist_indirect_index_load
  // CHECK: scf.for
  // CHECK:   ttg.async_wait {{.*}} {num = 2 : i32}
  // CHECK:   ttg.local_load {{.*}} : !ttg.memdesc<64xf32,
  // CHECK:   %[[IDX:.*]] = tt.load
  // CHECK:   tt.addptr {{.*}}, %[[IDX]]
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK-NOT: tt.load
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   ttpg.warp_group_dot
  // CHECK-NOT: tt.load
  // CHECK:   scf.yield
  tt.func @hoist_indirect_index_load(
      %idx_ptr: tensor<64x!tt.ptr<i32>, #blocked_sc>, %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>,
      %kv0_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %kv1_r: tensor<64x64xf8E4M3FN, #dot_a>, %init_tok: !ttg.async.token, %n: i32)
      -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %res:7 = scf.for %iv = %c0 to %n step %c1 iter_args(
        %acc0 = %z, %acc1 = %z, %idx = %c0, %t_kv0_0 = %init_tok, %t_kv0_1 = %init_tok, %t_sc_0 = %init_tok, %t_sc_1 = %init_tok)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %w = ttg.async_wait %t_kv0_0, %t_sc_0 {num = 2 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv0_r = ttg.local_load %kv0_v token %w : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %pv0 = ttpg.warp_group_dot %kv0_r, %p0, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w = ttpg.warp_group_dot_wait %pv0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %pv1 = ttpg.warp_group_dot %kv1_r, %p0, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv1_w = ttpg.warp_group_dot_wait %pv1 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %nidx = arith.xori %idx, %c1 : i32
      %tidx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>, #blocked_sc>
      %tidx_s = ttg.convert_layout %tidx : tensor<64xi32, #blocked_sc> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_kv}>>
      %tidx_2d = tt.expand_dims %tidx_s {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_kv}>> -> tensor<64x1xi32, #blocked_kv>
      %tidx_kv = tt.broadcast %tidx_2d : tensor<64x1xi32, #blocked_kv> -> tensor<64x64xi32, #blocked_kv>
      %kv0_p = tt.addptr %kv0_ptr, %tidx_kv : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv0 = ttg.async_copy_global_to_local %kv0_p, %kv0_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv0 = ttg.async_commit_group tokens %cp_kv0
      %sc_p = tt.addptr %sc_ptr, %tidx : tensor<64x!tt.ptr<f32>, #blocked_sc>, tensor<64xi32, #blocked_sc>
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp_sc = ttg.async_copy_global_to_local %sc_p, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g_sc = ttg.async_commit_group tokens %cp_sc
      scf.yield %pv0_w, %pv1_w, %nidx, %t_kv0_1, %g_kv0, %t_sc_1, %g_sc : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0, %res#1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // 3. Intervening global store blocks hoisting async_copy and its index load.
  // CHECK-LABEL: tt.func @blocked_by_global_store
  // CHECK: scf.for
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   tt.store
  // CHECK:   tt.load
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @blocked_by_global_store(
      %idx_ptr: tensor<64x!tt.ptr<i32>, #blocked_sc>, %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>,
      %out_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>, %kv0_r: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %init_tok: !ttg.async.token, %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %res:3 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %tok = %init_tok) -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %pv0 = ttpg.warp_group_dot %kv0_r, %p0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w = ttpg.warp_group_dot_wait %pv0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      tt.store %out_ptr, %sc_val : tensor<64x!tt.ptr<f32>, #blocked_sc>
      %nidx = arith.xori %idx, %c1 : i32
      %tidx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>, #blocked_sc>
      %sc_p = tt.addptr %sc_ptr, %tidx : tensor<64x!tt.ptr<f32>, #blocked_sc>, tensor<64xi32, #blocked_sc>
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp = ttg.async_copy_global_to_local %sc_p, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g = ttg.async_commit_group tokens %cp
      scf.yield %pv0_w, %nidx, %g : tensor<64x16xf32, #mma>, i32, !ttg.async.token
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }

  // 4. Intervening CTA local_barrier blocks hoisting async_copy across it.
  // CHECK-LABEL: tt.func @blocked_by_local_barrier
  // CHECK: scf.for
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttg.local_barrier
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @blocked_by_local_barrier(
      %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>, %kv0_r: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %init_tok: !ttg.async.token, %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %res:3 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %tok = %init_tok) -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %pv0 = ttpg.warp_group_dot %kv0_r, %p0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w = ttpg.warp_group_dot_wait %pv0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      ttg.local_barrier
      %nidx = arith.xori %idx, %c1 : i32
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp = ttg.async_copy_global_to_local %sc_ptr, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g = ttg.async_commit_group tokens %cp
      scf.yield %pv0_w, %nidx, %g : tensor<64x16xf32, #mma>, i32, !ttg.async.token
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }

  // 5. Partial warp_group_dot_wait {pendings = 1} leaves d1 in flight, so
  // async_copy(kv0) must NOT hoist into the in-flight window (which would
  // cause MembarAnalysis to clear d1's SMEM read interval prematurely).
  // CHECK-LABEL: tt.func @respects_sunk_warp_group_dot_wait
  // CHECK: %[[KV0_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN,
  // CHECK: %[[KV1_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN,
  // CHECK: scf.for
  // CHECK:   ttg.async_wait {{.*}} {num = 2 : i32}
  // CHECK:   %[[D0:.*]] = ttpg.warp_group_dot
  // CHECK:   %[[D1:.*]] = ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D0]], {{.*}} {pendings = 1 : i32}
  // CHECK-NOT: ttg.async_copy_global_to_local
  // CHECK:   %[[D2:.*]] = ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D1]], {{.*}} {pendings = 1 : i32}
  // CHECK:   ttpg.warp_group_dot_wait %[[D2]], {{.*}} {pendings = 0 : i32}
  // CHECK:   %[[KV0_NEXT:.*]] = ttg.memdesc_index %[[KV0_ALLOC]][
  // CHECK:   %[[CP_KV0:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[KV0_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_KV0]]
  // CHECK:   %[[KV1_NEXT:.*]] = ttg.memdesc_index %[[KV1_ALLOC]][
  // CHECK:   %[[CP_KV1:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[KV1_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_KV1]]
  // CHECK:   scf.yield
  tt.func @respects_sunk_warp_group_dot_wait(
      %kv0_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, %kv1_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %kv2_smem: !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %init_tok: !ttg.async.token, %n: i32) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %kv1_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %res:8 = scf.for %iv = %c0 to %n step %c1 iter_args(
        %acc0 = %z, %acc1 = %z, %acc2 = %z, %idx = %c0, %t0_0 = %init_tok, %t0_1 = %init_tok, %t1_0 = %init_tok, %t1_1 = %init_tok)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %w = ttg.async_wait %t0_0, %t1_0 {num = 2 : i32}
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %kv1_v = ttg.memdesc_index %kv1_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %d0 = ttpg.warp_group_dot %kv0_v, %b, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %kv1_v, %b, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %w0:3 = ttpg.warp_group_dot_wait %d0, %kv0_v, %b {pendings = 1 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %d2 = ttpg.warp_group_dot %kv2_smem, %b, %acc2 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %w1:3 = ttpg.warp_group_dot_wait %d1, %kv1_v, %b {pendings = 1 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %w2:3 = ttpg.warp_group_dot_wait %d2, %kv2_smem, %b {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %nidx = arith.xori %idx, %c1 : i32
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %cp_kv0 = ttg.async_copy_global_to_local %kv0_ptr, %kv0_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %g_kv0 = ttg.async_commit_group tokens %cp_kv0
      %kv1_i = ttg.memdesc_index %kv1_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %cp_kv1 = ttg.async_copy_global_to_local %kv1_ptr, %kv1_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %g_kv1 = ttg.async_commit_group tokens %cp_kv1
      scf.yield %w0#0, %w1#0, %w2#0, %nidx, %t0_1, %g_kv0, %t1_1, %g_kv1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0, %res#1, %res#2 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // 6. Simple single-dot GEMM loop (even RS-WGMMA) is left untouched.
  // CHECK-LABEL: tt.func @single_dot_loop_untouched
  // CHECK: scf.for
  // CHECK:   ttg.async_wait {{.*}} {num = 0 : i32}
  // CHECK:   ttg.local_load
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @single_dot_loop_untouched(
      %a_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %init_tok: !ttg.async.token, %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %a_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %b_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x16xf8E4M3FN, #shared_t, #smem, mutable>
    %res:4 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %ta = %init_tok, %tb = %init_tok) -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token) : i32 {
      %w = ttg.async_wait %ta, %tb {num = 0 : i32}
      %a_v = ttg.memdesc_index %a_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %b_v = ttg.memdesc_index %b_alloc[%idx] : !ttg.memdesc<2x64x16xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %a_r = ttg.local_load %a_v token %w : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_r, %b_v, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %dw:2 = ttpg.warp_group_dot_wait %d, %b_v {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %nidx = arith.xori %idx, %c1 : i32
      %a_i = ttg.memdesc_index %a_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_a = ttg.async_copy_global_to_local %a_ptr, %a_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_a = ttg.async_commit_group tokens %cp_a
      %b_i = ttg.memdesc_index %b_alloc[%nidx] : !ttg.memdesc<2x64x16xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_b = ttg.async_copy_global_to_local %b_ptr, %b_i : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %g_b = ttg.async_commit_group tokens %cp_b
      scf.yield %dw#0, %nidx, %g_a, %g_b : tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }

  // 7. Separate uncombined async_wait ops tighten num when commit order swaps.
  // CHECK-LABEL: tt.func @uncombined_waits_recompute_num
  // CHECK: scf.for
  // CHECK:   ttg.async_wait {{.*}} {num = 2 : i32}
  // CHECK:   ttg.async_wait {{.*}} {num = 2 : i32}
  // CHECK:   ttg.local_load {{.*}} : !ttg.memdesc<64xf32,
  // CHECK:   ttg.async_copy_global_to_local {{.*}} -> <64xf32,
  // CHECK:   ttg.async_commit_group
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttg.async_copy_global_to_local {{.*}} -> <64x64xf8E4M3FN,
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @uncombined_waits_recompute_num(
      %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>, %kv_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %init_tok: !ttg.async.token, %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %kv_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %res:6 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %t_kv_0 = %init_tok, %t_kv_1 = %init_tok, %t_sc_0 = %init_tok, %t_sc_1 = %init_tok)
        -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %w_kv = ttg.async_wait %t_kv_0 {num = 3 : i32}
      %w_sc = ttg.async_wait %t_sc_0 {num = 2 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w_sc : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %kv_v = ttg.memdesc_index %kv_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv_r = ttg.local_load %kv_v token %w_kv : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %pv0 = ttpg.warp_group_dot %kv_r, %p0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w = ttpg.warp_group_dot_wait %pv0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %nidx = arith.xori %idx, %c1 : i32
      %kv_i = ttg.memdesc_index %kv_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv = ttg.async_copy_global_to_local %kv_ptr, %kv_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv = ttg.async_commit_group tokens %cp_kv
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp_sc = ttg.async_copy_global_to_local %sc_ptr, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g_sc = ttg.async_commit_group tokens %cp_sc
      scf.yield %pv0_w, %nidx, %t_kv_1, %g_kv, %t_sc_1, %g_sc : tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }

  // 8. Conditional warp_group_dot_wait inside scf.if must NOT retire an
  // in-flight async dot reading kv0, so async_copy(kv0) must not hoist.
  // CHECK-LABEL: tt.func @blocked_by_conditional_dot_wait
  // CHECK: scf.for
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   scf.if
  // CHECK:     ttpg.warp_group_dot_wait
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @blocked_by_conditional_dot_wait(
      %kv0_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, %kv1_smem: !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %cond: i1, %init_tok: !ttg.async.token, %n: i32)
      -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %res:4 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc0 = %z, %acc1 = %z, %idx = %c0, %tok = %init_tok) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %d0 = ttpg.warp_group_dot %kv0_v, %b, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %d0_if = scf.if %cond -> (tensor<64x16xf32, #mma>) {
        %w0:2 = ttpg.warp_group_dot_wait %d0, %kv0_v {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
        scf.yield %w0#0 : tensor<64x16xf32, #mma>
      } else {
        scf.yield %d0 : tensor<64x16xf32, #mma>
      }
      %d1 = ttpg.warp_group_dot %kv1_smem, %b, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %nidx = arith.xori %idx, %c1 : i32
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %cp = ttg.async_copy_global_to_local %kv0_ptr, %kv0_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %g = ttg.async_commit_group tokens %cp
      scf.yield %d0_if, %d1, %nidx, %g : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token
    }
    tt.return %res#0, %res#1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // 9. Escaped post-loop !ttg.async.token result disables hoisting in that loop.
  // CHECK-LABEL: tt.func @blocked_by_escaped_async_token
  // CHECK: scf.for
  // CHECK:   ttg.local_load {{.*}} : !ttg.memdesc<64xf32,
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @blocked_by_escaped_async_token(
      %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>, %kv0_r: tensor<64x64xf8E4M3FN, #dot_a>,
      %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %init_tok: !ttg.async.token, %n: i32)
      -> (tensor<64x16xf32, #mma>, !ttg.async.token) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %res:3 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %tok = %init_tok) -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %pv0 = ttpg.warp_group_dot %kv0_r, %p0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w = ttpg.warp_group_dot_wait %pv0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %nidx = arith.xori %idx, %c1 : i32
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp = ttg.async_copy_global_to_local %sc_ptr, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g = ttg.async_commit_group tokens %cp
      scf.yield %pv0_w, %nidx, %g : tensor<64x16xf32, #mma>, i32, !ttg.async.token
    }
    tt.return %res#0, %res#2 : tensor<64x16xf32, #mma>, !ttg.async.token
  }

  // 10. Partial dot wait (pendings = 1) retires only the oldest dot in FIFO
  // order; a second dot reading the same root stays in flight until its own
  // result-only wait retires it, keeping async_copy(kv0) after that wait.
  // CHECK-LABEL: tt.func @partial_dot_wait_two_dots_same_root
  // CHECK: scf.for
  // CHECK:   %[[D0:.*]] = ttpg.warp_group_dot
  // CHECK:   %[[D1:.*]] = ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D0]], {{.*}} {pendings = 1 : i32}
  // CHECK:   %[[D2:.*]] = ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D1]] {pendings = 1 : i32}
  // CHECK:   ttpg.warp_group_dot_wait %[[D2]] {pendings = 0 : i32}
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @partial_dot_wait_two_dots_same_root(
      %kv0_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %kv2_smem: !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %init_tok: !ttg.async.token, %n: i32)
      -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %res:5 = scf.for %iv = %c0 to %n step %c1 iter_args(
        %acc0 = %z, %acc1 = %z, %acc2 = %z, %idx = %c0, %tok = %init_tok)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %d0 = ttpg.warp_group_dot %kv0_v, %b0, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %kv0_v, %b1, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %w0:3 = ttpg.warp_group_dot_wait %d0, %kv0_v, %b0 {pendings = 1 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %d2 = ttpg.warp_group_dot %kv2_smem, %b0, %acc2 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %w1 = ttpg.warp_group_dot_wait %d1 {pendings = 1 : i32} : tensor<64x16xf32, #mma>
      %w2 = ttpg.warp_group_dot_wait %d2 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %nidx = arith.xori %idx, %c1 : i32
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %cp_kv0 = ttg.async_copy_global_to_local %kv0_ptr, %kv0_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %g_kv0 = ttg.async_commit_group tokens %cp_kv0
      scf.yield %w0#0, %w1, %w2, %nidx, %g_kv0 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token
    }
    tt.return %res#0, %res#1, %res#2 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // 11. Tokenless post-loop async_wait {num > 0} before any wait 0 drains
  // commits blocks reordering commits inside the loop.
  // CHECK-LABEL: tt.func @blocked_by_post_loop_tokenless_async_wait
  // CHECK: scf.for
  // CHECK:   ttg.local_load {{.*}} : !ttg.memdesc<64xf32,
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttg.async_copy_global_to_local {{.*}} -> <64x64xf8E4M3FN,
  // CHECK:   ttg.async_commit_group
  // CHECK:   ttg.async_copy_global_to_local {{.*}} -> <64xf32,
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  // CHECK: ttg.async_wait {num = 1 : i32}
  tt.func @blocked_by_post_loop_tokenless_async_wait(
      %sc_ptr: tensor<64x!tt.ptr<f32>, #blocked_sc>, %kv_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %p0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, %init_tok: !ttg.async.token, %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %sc_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %kv_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %res:6 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %t_kv_0 = %init_tok, %t_kv_1 = %init_tok, %t_sc_0 = %init_tok, %t_sc_1 = %init_tok)
        -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %w = ttg.async_wait %t_kv_0, %t_sc_0 {num = 2 : i32}
      %sc_v = ttg.memdesc_index %sc_alloc[%idx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %sc_val = ttg.local_load %sc_v token %w : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
      %kv_v = ttg.memdesc_index %kv_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %kv_r = ttg.local_load %kv_v token %w : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %pv0 = ttpg.warp_group_dot %kv_r, %p0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %pv0_w = ttpg.warp_group_dot_wait %pv0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %nidx = arith.xori %idx, %c1 : i32
      %kv_i = ttg.memdesc_index %kv_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %cp_kv = ttg.async_copy_global_to_local %kv_ptr, %kv_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_t, #smem, mutable>
      %g_kv = ttg.async_commit_group tokens %cp_kv
      %sc_i = ttg.memdesc_index %sc_alloc[%nidx] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %cp_sc = ttg.async_copy_global_to_local %sc_ptr, %sc_i : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
      %g_sc = ttg.async_commit_group tokens %cp_sc
      scf.yield %pv0_w, %nidx, %t_kv_1, %g_kv, %t_sc_1, %g_sc : tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    ttg.async_wait {num = 1 : i32}
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }

  // 12. Single-dot split RS-WGMMA chain (reshape -> trans -> split ->
  // convert_layout -> dots) is left untouched; refill copy stays after both dots.
  // CHECK-LABEL: tt.func @single_dot_split_rs_wgmma_untouched
  // CHECK: scf.for
  // CHECK:   ttg.local_load
  // CHECK:   tt.reshape
  // CHECK:   tt.trans
  // CHECK:   tt.split
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait
  // CHECK:   ttg.async_copy_global_to_local
  // CHECK:   ttg.async_commit_group
  // CHECK:   scf.yield
  tt.func @single_dot_split_rs_wgmma_untouched(
      %a_ptr: tensor<64x128x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %init_tok: !ttg.async.token, %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %a_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x128xf8E4M3FN, #shared_a, #smem, mutable>
    %res:3 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %z, %idx = %c0, %tok = %init_tok) -> (tensor<64x16xf32, #mma>, i32, !ttg.async.token) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %a_v = ttg.memdesc_index %a_alloc[%idx] : !ttg.memdesc<2x64x128xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x128xf8E4M3FN, #shared_a, #smem, mutable>
      %a_r = ttg.local_load %a_v token %w : !ttg.memdesc<64x128xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x128xf8E4M3FN, #blocked_kv>
      %a_rs = tt.reshape %a_r allow_reorder : tensor<64x128xf8E4M3FN, #blocked_kv> -> tensor<64x2x64xf8E4M3FN, #blocked_rs>
      %a_tr = tt.trans %a_rs {order = array<i32: 0, 2, 1>} : tensor<64x2x64xf8E4M3FN, #blocked_rs> -> tensor<64x64x2xf8E4M3FN, #blocked_split>
      %a0, %a1 = tt.split %a_tr : tensor<64x64x2xf8E4M3FN, #blocked_split> -> tensor<64x64xf8E4M3FN, #blocked_kv>
      %a0_d = ttg.convert_layout %a0 : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #dot_a>
      %d0 = ttpg.warp_group_dot %a0_d, %b0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %a1_d = ttg.convert_layout %a1 : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #dot_a>
      %d1 = ttpg.warp_group_dot %a1_d, %b1, %d0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %dw:3 = ttpg.warp_group_dot_wait %d1, %b0, %b1 {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %nidx = arith.xori %idx, %c1 : i32
      %a_i = ttg.memdesc_index %a_alloc[%nidx] : !ttg.memdesc<2x64x128xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x128xf8E4M3FN, #shared_a, #smem, mutable>
      %cp_a = ttg.async_copy_global_to_local %a_ptr, %a_i : tensor<64x128x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x128xf8E4M3FN, #shared_a, #smem, mutable>
      %g_a = ttg.async_commit_group tokens %cp_a
      scf.yield %dw#0, %nidx, %g_a : tensor<64x16xf32, #mma>, i32, !ttg.async.token
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }

  // 13. Async WGMMA launched after refill and carried over the loop backedge
  // must keep the refill after the next iteration's accumulator-only drain.
  // CHECK-LABEL: tt.func @backedge_wgmma
  // CHECK: scf.for
  // CHECK-NOT: ttg.async_copy_global_to_local
  // CHECK: ttpg.warp_group_dot_wait
  // CHECK: ttg.async_copy_global_to_local
  tt.func @backedge_wgmma(
      %init: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %refill: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %input: tensor<64xf32, #blocked_sc>) -> (tensor<64x16xf32, #mma>, f32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %zero = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %scalar_zero = arith.constant 0.0 : f32
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %slot = ttg.memdesc_index %buffer[%c0] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %copy0 = ttg.async_copy_global_to_local %init, %slot : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %commit0 = ttg.async_commit_group tokens %copy0
    %ready0 = ttg.async_wait %commit0 {num = 0 : i32}
    %initial = ttpg.warp_group_dot %slot, %b, %zero {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
    %loop:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%outstanding = %initial, %sum = %scalar_zero) -> (tensor<64x16xf32, #mma>, f32) : i32 {
      %entry = ttg.async_wait {num = 0 : i32}
      %r = "tt.reduce"(%input) <{axis = 0 : i32}> ({
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        tt.reduce.return %s : f32
      }) : (tensor<64xf32, #blocked_sc>) -> f32
      %completed = ttpg.warp_group_dot_wait %outstanding {pendings = 0 : i32} : tensor<64x16xf32, #mma>
      %copy = ttg.async_copy_global_to_local %refill, %slot : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %commit = ttg.async_commit_group tokens %copy
      %ready = ttg.async_wait %commit {num = 0 : i32}
      %launch = ttpg.warp_group_dot %slot, %b, %completed {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %next_sum = arith.addf %sum, %r : f32
      scf.yield %launch, %next_sum : tensor<64x16xf32, #mma>, f32
    }
    %final = ttpg.warp_group_dot_wait %loop#0 {pendings = 0 : i32} : tensor<64x16xf32, #mma>
    tt.return %final, %loop#1 : tensor<64x16xf32, #mma>, f32
  }

  // 14. Memdesc forwarded through scf.while must trace back to the same
  // local_alloc root so the refill copy cannot hoist ahead of local_load.
  // CHECK-LABEL: tt.func @while_memdesc_alias
  // CHECK: scf.for
  // CHECK-NOT: ttg.async_copy_global_to_local
  // CHECK: ttg.local_load
  // CHECK: ttg.async_copy_global_to_local
  tt.func @while_memdesc_alias(
      %init: tensor<64x!tt.ptr<f32>, #blocked_sc>,
      %refill: tensor<64x!tt.ptr<f32>, #blocked_sc>) -> f32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %true = arith.constant true
    %false = arith.constant false
    %zero = arith.constant 0.0 : f32
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>
    %write_slot = ttg.memdesc_index %buffer[%c0] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
    %copy0 = ttg.async_copy_global_to_local %init, %write_slot : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
    %commit0 = ttg.async_commit_group tokens %copy0
    %result:3 = scf.while (%run = %true, %desc = %buffer, %old = %zero) : (i1, !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>, f32) -> (i1, !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>, f32) {
      scf.condition(%run) %run, %desc, %old : i1, !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>, f32
    } do {
    ^bb0(%enabled: i1, %alias: !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>, %old: f32):
      %read_slot = ttg.memdesc_index %alias[%c0] : !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable> -> !ttg.memdesc<64xf32, #shared_sc, #smem, mutable>
      %total = scf.for %i = %c0 to %c2 step %c1 iter_args(%sum = %old) -> (f32) : i32 {
        %ready = ttg.async_wait {num = 0 : i32}
        %value = ttg.local_load %read_slot token %ready : !ttg.memdesc<64xf32, #shared_sc, #smem, mutable> -> tensor<64xf32, #blocked_sc>
        %r = "tt.reduce"(%value) <{axis = 0 : i32}> ({
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          tt.reduce.return %s : f32
        }) : (tensor<64xf32, #blocked_sc>) -> f32
        %copy = ttg.async_copy_global_to_local %refill, %write_slot : tensor<64x!tt.ptr<f32>, #blocked_sc> -> <64xf32, #shared_sc, #smem, mutable>
        %commit = ttg.async_commit_group tokens %copy
        %next_sum = arith.addf %sum, %r : f32
        scf.yield %next_sum : f32
      }
      %drain = ttg.async_wait {num = 0 : i32}
      scf.yield %false, %alias, %total : i1, !ttg.memdesc<2x64xf32, #shared_sc, #smem, mutable>, f32
    }
    tt.return %result#2 : f32
  }

  // 15. Inner scf.for nested inside scf.if inside an outer scf.for: an async
  // WGMMA reading %slot launched in the scf.if (after the inner loop or in the
  // else branch) and carried over the outer loop backedge must prevent
  // hoisting the inner refill copy ahead of warp_group_dot_wait.
  // CHECK-LABEL: tt.func @nested_if_outer_loop_backedge_wgmma
  // CHECK: scf.if
  // CHECK:   scf.for
  // CHECK-NOT: ttg.async_copy_global_to_local
  // CHECK:     ttpg.warp_group_dot_wait
  // CHECK:     ttg.async_copy_global_to_local
  tt.func @nested_if_outer_loop_backedge_wgmma(
      %refill: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %input: tensor<64xf32, #blocked_sc>, %cond: i1)
      -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %zero = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %scalar_zero = arith.constant 0.0 : f32
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %slot = ttg.memdesc_index %buffer[%c0] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %outer = scf.for %o = %c0 to %c2 step %c1 iter_args(%outstanding = %zero) -> (tensor<64x16xf32, #mma>) : i32 {
      %next = scf.if %cond -> (tensor<64x16xf32, #mma>) {
        %inner:2 = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %outstanding, %sum = %scalar_zero) -> (tensor<64x16xf32, #mma>, f32) : i32 {
          %entry = ttg.async_wait {num = 0 : i32}
          %r = "tt.reduce"(%input) <{axis = 0 : i32}> ({
          ^bb0(%x: f32, %y: f32):
            %s = arith.addf %x, %y : f32
            tt.reduce.return %s : f32
          }) : (tensor<64xf32, #blocked_sc>) -> f32
          %completed = ttpg.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<64x16xf32, #mma>
          %copy = ttg.async_copy_global_to_local %refill, %slot : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
          %commit = ttg.async_commit_group tokens %copy
          %next_sum = arith.addf %sum, %r : f32
          scf.yield %completed, %next_sum : tensor<64x16xf32, #mma>, f32
        }
        %ready = ttg.async_wait {num = 0 : i32}
        %launch = ttpg.warp_group_dot %slot, %b, %inner#0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
        scf.yield %launch : tensor<64x16xf32, #mma>
      } else {
        %launch_else = ttpg.warp_group_dot %slot, %b, %outstanding {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
        scf.yield %launch_else : tensor<64x16xf32, #mma>
      }
      scf.yield %next : tensor<64x16xf32, #mma>
    }
    %final = ttpg.warp_group_dot_wait %outer {pendings = 0 : i32} : tensor<64x16xf32, #mma>
    tt.return %final : tensor<64x16xf32, #mma>
  }

  // 16. Async TMA local-to-global store launched after refill and carried over
  // the loop backedge: a partial async_tma_store_wait {pendings = 1} only
  // retires the older store (%other), leaving %slot's TMA store in flight, so
  // the refill copy must NOT hoist ahead of reduce.
  // CHECK-LABEL: tt.func @backedge_tma_store_partial_wait
  // CHECK: scf.for
  // CHECK:   ttpg.async_tma_store_wait {pendings = 1 : i32}
  // CHECK-NOT: ttg.async_copy_global_to_local
  // CHECK:   "tt.reduce"
  // CHECK:   ttg.async_copy_global_to_local
  tt.func @backedge_tma_store_partial_wait(
      %refill: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %desc0: !tt.tensordesc<tensor<64x64xf8E4M3FN, #shared_a>>,
      %desc1: !tt.tensordesc<tensor<64x64xf8E4M3FN, #shared_a>>,
      %other: !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>,
      %input: tensor<64xf32, #blocked_sc>) -> f32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %scalar_zero = arith.constant 0.0 : f32
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %slot = ttg.memdesc_index %buffer[%c0] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %sum = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %scalar_zero) -> (f32) : i32 {
      ttpg.async_tma_store_wait {pendings = 1 : i32}
      %r = "tt.reduce"(%input) <{axis = 0 : i32}> ({
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        tt.reduce.return %s : f32
      }) : (tensor<64xf32, #blocked_sc>) -> f32
      %copy = ttg.async_copy_global_to_local %refill, %slot : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %commit = ttg.async_commit_group tokens %copy
      %ready = ttg.async_wait %commit {num = 0 : i32}
      ttpg.async_tma_copy_local_to_global %desc0[%c0, %c0] %other : !tt.tensordesc<tensor<64x64xf8E4M3FN, #shared_a>>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      ttpg.async_tma_copy_local_to_global %desc1[%c0, %c0] %slot : !tt.tensordesc<tensor<64x64xf8E4M3FN, #shared_a>>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %next = arith.addf %acc, %r : f32
      scf.yield %next : f32
    }
    ttpg.async_tma_store_wait {pendings = 0 : i32}
    tt.return %sum : f32
  }

  // 17. When overlapped async dots (d0, d1) are fully drained by a
  // warp_group_dot_wait {pendings = 0} before d2, both refills hoist after the
  // draining wait and before d2.
  // CHECK-LABEL: tt.func @hoist_after_drained_overlapped_dots
  // CHECK: %[[KV0_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN,
  // CHECK: %[[KV1_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN,
  // CHECK: scf.for
  // CHECK:   %[[D0:.*]] = ttpg.warp_group_dot
  // CHECK:   %[[D1:.*]] = ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D0]], %[[D1]], {{.*}} {pendings = 0 : i32}
  // CHECK:   %[[KV0_NEXT:.*]] = ttg.memdesc_index %[[KV0_ALLOC]][
  // CHECK:   %[[CP_KV0:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[KV0_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_KV0]]
  // CHECK:   %[[KV1_NEXT:.*]] = ttg.memdesc_index %[[KV1_ALLOC]][
  // CHECK:   %[[CP_KV1:.*]] = ttg.async_copy_global_to_local {{.*}}, %[[KV1_NEXT]]
  // CHECK:   ttg.async_commit_group tokens %[[CP_KV1]]
  // CHECK:   %[[D2:.*]] = ttpg.warp_group_dot
  // CHECK:   ttpg.warp_group_dot_wait %[[D2]], {{.*}} {pendings = 0 : i32}
  // CHECK:   scf.yield
  tt.func @hoist_after_drained_overlapped_dots(
      %kv0_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, %kv1_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %kv2_smem: !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %init_tok: !ttg.async.token, %n: i32) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<64x16xf32, #mma>
    %kv0_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %kv1_alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable>
    %res:8 = scf.for %iv = %c0 to %n step %c1 iter_args(
        %acc0 = %z, %acc1 = %z, %acc2 = %z, %idx = %c0, %t0_0 = %init_tok, %t0_1 = %init_tok, %t1_0 = %init_tok, %t1_1 = %init_tok)
        -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %w = ttg.async_wait %t0_0, %t1_0 {num = 2 : i32}
      %kv0_v = ttg.memdesc_index %kv0_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %kv1_v = ttg.memdesc_index %kv1_alloc[%idx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %d0 = ttpg.warp_group_dot %kv0_v, %b, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %kv1_v, %b, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %w01:5 = ttpg.warp_group_dot_wait %d0, %d1, %kv0_v, %kv1_v, %b {pendings = 0 : i32} : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %d2 = ttpg.warp_group_dot %kv2_smem, %b, %acc2 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma>
      %w2:3 = ttpg.warp_group_dot_wait %d2, %kv2_smem, %b {pendings = 0 : i32} : tensor<64x16xf32, #mma>, !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>, !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>
      %nidx = arith.xori %idx, %c1 : i32
      %kv0_i = ttg.memdesc_index %kv0_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %cp_kv0 = ttg.async_copy_global_to_local %kv0_ptr, %kv0_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %g_kv0 = ttg.async_commit_group tokens %cp_kv0
      %kv1_i = ttg.memdesc_index %kv1_alloc[%nidx] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_a, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %cp_kv1 = ttg.async_copy_global_to_local %kv1_ptr, %kv1_i : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv> -> <64x64xf8E4M3FN, #shared_a, #smem, mutable>
      %g_kv1 = ttg.async_commit_group tokens %cp_kv1
      scf.yield %w01#0, %w01#1, %w2#0, %nidx, %t0_1, %g_kv0, %t1_1, %g_kv1 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    tt.return %res#0, %res#1, %res#2 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }
}
