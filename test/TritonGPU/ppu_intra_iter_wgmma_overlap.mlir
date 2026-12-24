// RUN: triton-opt %s -tritongpu-pipeline | FileCheck %s
// RUN: triton-opt %s -tritongpu-pipeline -triton-ppu-hoist-transposed-8bit-unpermute | FileCheck %s --check-prefix=HOIST

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#shared_row = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_p = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Independent back-to-back QK-style WGMMAs overlap with pendings = 3, 2, 1, 0.
  // CHECK-LABEL: tt.func @qk_back_to_back_overlap
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK-NEXT: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK-NEXT: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK-NEXT: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK-NEXT: ttpg.warp_group_dot_wait {{.*}} {pendings = 3 : i32}
  // CHECK: arith.mulf
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 2 : i32}
  // CHECK: arith.mulf
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: arith.mulf
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK: arith.mulf
  // HOIST-LABEL: tt.func @qk_back_to_back_overlap
  tt.func @qk_back_to_back_overlap(
      %a0: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>, %a1: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %a2: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>, %a3: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>, %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %b2: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>, %b3: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %sc: tensor<64x16xf32, #mma>, %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %d0 = ttpg.warp_group_dot %a0, %b0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %a1, %b1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %d2 = ttpg.warp_group_dot %a2, %b2, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %d3 = ttpg.warp_group_dot %a3, %b3, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %m0 = arith.mulf %d0, %sc : tensor<64x16xf32, #mma>
      %m1 = arith.mulf %d1, %sc : tensor<64x16xf32, #mma>
      %s01 = arith.addf %m0, %m1 : tensor<64x16xf32, #mma>
      %m2 = arith.mulf %d2, %sc : tensor<64x16xf32, #mma>
      %s012 = arith.addf %s01, %m2 : tensor<64x16xf32, #mma>
      %m3 = arith.mulf %d3, %sc : tensor<64x16xf32, #mma>
      %sum = arith.addf %s012, %m3 : tensor<64x16xf32, #mma>
      tt.store %out, %sum : tensor<64x16x!tt.ptr<f32>, #mma>
      scf.yield
    }
    tt.return
  }

  // Interleaved QK dot+scale+add chains hoist one lookahead dot (+ memdesc_index)
  // before each consumer wait so waits overlap at pendings = 1 until the final 0.
  // CHECK-LABEL: tt.func @qk_interleaved_lookahead_hoist
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttg.memdesc_index
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: arith.mulf
  // CHECK: ttg.memdesc_index
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // HOIST-LABEL: tt.func @qk_interleaved_lookahead_hoist
  tt.func @qk_interleaved_lookahead_hoist(
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %b2: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %sc: tensor<64x16xf32, #mma>, %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf0 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    %buf1 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    %buf2 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %slot = arith.andi %iv, %c1 : i32
      %kv0 = ttg.memdesc_index %buf0[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %d0 = ttpg.warp_group_dot %kv0, %b0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %m0 = arith.mulf %d0, %sc : tensor<64x16xf32, #mma>
      %kv1 = ttg.memdesc_index %buf1[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %d1 = ttpg.warp_group_dot %kv1, %b1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %m1 = arith.mulf %d1, %sc : tensor<64x16xf32, #mma>
      %s01 = arith.addf %m0, %m1 : tensor<64x16xf32, #mma>
      %kv2 = ttg.memdesc_index %buf2[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %d2 = ttpg.warp_group_dot %kv2, %b2, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %m2 = arith.mulf %d2, %sc : tensor<64x16xf32, #mma>
      %sum = arith.addf %s01, %m2 : tensor<64x16xf32, #mma>
      tt.store %out, %sum : tensor<64x16x!tt.ptr<f32>, #mma>
      scf.yield
    }
    tt.return
  }

  // PV-style RS-WGMMAs with loop-local `local_alloc` RHS operands overlap at
  // depth 2 (pendings = 1 before each subsequent local_alloc, final pendings = 0
  // before scf.yield) and compose with -triton-ppu-hoist-transposed-8bit-unpermute.
  // CHECK-LABEL: tt.func @pv_bounded_local_alloc_overlap
  // CHECK: scf.for
  // CHECK: ttg.local_alloc %arg0
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttg.local_alloc %arg1
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: ttg.local_alloc %arg2
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: ttg.local_alloc %arg3
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK: scf.yield
  //
  // HOIST-LABEL: tt.func @pv_bounded_local_alloc_overlap
  // HOIST: scf.for
  // HOIST: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // HOIST: ttpg.warp_group_dot {{.*}}isAsync = true
  // HOIST: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // HOIST: ttpg.warp_group_dot {{.*}}isAsync = true
  // HOIST: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // HOIST: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // HOIST: ttpg.warp_group_dot {{.*}}isAsync = true
  // HOIST: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // HOIST: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // HOIST: ttpg.warp_group_dot {{.*}}isAsync = true
  // HOIST: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // HOIST: scf.yield
  // HOIST-COUNT-4: ttpg.unpermute_mma_rows
  tt.func @pv_bounded_local_alloc_overlap(
      %p0: tensor<64x16xf8E4M3FN, #blocked_p>, %p1: tensor<64x16xf8E4M3FN, #blocked_p>,
      %p2: tensor<64x16xf8E4M3FN, #blocked_p>, %p3: tensor<64x16xf8E4M3FN, #blocked_p>,
      %alpha: tensor<1x16xf32, #mma>, %n: i32)
      -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %kv_buf0 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    %kv_buf1 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    %kv_buf2 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    %kv_buf3 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable>
    %res:4 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc0 = %zero, %acc1 = %zero, %acc2 = %zero, %acc3 = %zero) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>) : i32 {
      %slot = arith.andi %iv, %c1 : i32
      %alpha_b = tt.broadcast %alpha : tensor<1x16xf32, #mma> -> tensor<64x16xf32, #mma>
      %pm0 = ttg.local_alloc %p0 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %kv0 = ttg.memdesc_index %kv_buf0[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %kv0_t = ttg.memdesc_trans %kv0 {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable>
      %vr0 = ttg.local_load %kv0_t : !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %sc0 = arith.mulf %acc0, %alpha_b : tensor<64x16xf32, #mma>
      %d0 = ttpg.warp_group_dot %vr0, %pm0, %sc0 {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %pm1 = ttg.local_alloc %p1 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %kv1 = ttg.memdesc_index %kv_buf1[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %kv1_t = ttg.memdesc_trans %kv1 {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable>
      %vr1 = ttg.local_load %kv1_t : !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %sc1 = arith.mulf %acc1, %alpha_b : tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %vr1, %pm1, %sc1 {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %pm2 = ttg.local_alloc %p2 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %kv2 = ttg.memdesc_index %kv_buf2[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %kv2_t = ttg.memdesc_trans %kv2 {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable>
      %vr2 = ttg.local_load %kv2_t : !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %sc2 = arith.mulf %acc2, %alpha_b : tensor<64x16xf32, #mma>
      %d2 = ttpg.warp_group_dot %vr2, %pm2, %sc2 {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %pm3 = ttg.local_alloc %p3 : (tensor<64x16xf8E4M3FN, #blocked_p>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
      %kv3 = ttg.memdesc_index %kv_buf3[%slot] : !ttg.memdesc<2x64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %kv3_t = ttg.memdesc_trans %kv3 {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable>
      %vr3 = ttg.local_load %kv3_t : !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %sc3 = arith.mulf %acc3, %alpha_b : tensor<64x16xf32, #mma>
      %d3 = ttpg.warp_group_dot %vr3, %pm3, %sc3 {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #dot_a> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      scf.yield %d0, %d1, %d2, %d3 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
    }
    tt.return %res#0, %res#1, %res#2, %res#3 : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>
  }

  // Dependent dot chain stays conservative with pendings = 0 between dots.
  // CHECK-LABEL: tt.func @dependent_dot_chain_conservative
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // HOIST-LABEL: tt.func @dependent_dot_chain_conservative
  tt.func @dependent_dot_chain_conservative(
      %a0: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>, %a1: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>, %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %d0 = ttpg.warp_group_dot %a0, %b0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %d1 = ttpg.warp_group_dot %a1, %b1, %d0 {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      tt.store %out, %d1 : tensor<64x16x!tt.ptr<f32>, #mma>
      scf.yield
    }
    tt.return
  }

  // Explicit CTA barrier drains in-flight dots conservatively with pendings = 0.
  // CHECK-LABEL: tt.func @barrier_blocks_overlap
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK: ttg.local_barrier
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // HOIST-LABEL: tt.func @barrier_blocks_overlap
  tt.func @barrier_blocks_overlap(
      %a0: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>, %a1: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>, %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %d0 = ttpg.warp_group_dot %a0, %b0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      ttg.local_barrier
      %d1 = ttpg.warp_group_dot %a1, %b1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %sum = arith.addf %d0, %d1 : tensor<64x16xf32, #mma>
      tt.store %out, %sum : tensor<64x16x!tt.ptr<f32>, #mma>
      scf.yield
    }
    tt.return
  }

  // Overwriting an in-flight dot's SMEM operand forces pendings = 0 before store.
  // CHECK-LABEL: tt.func @smem_clobber_blocks_overlap
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK: ttg.local_store
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // HOIST-LABEL: tt.func @smem_clobber_blocks_overlap
  tt.func @smem_clobber_blocks_overlap(
      %new_a: tensor<64x64xf8E4M3FN, #blocked_a>,
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>, %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
    scf.for %iv = %c0 to %n step %c1 : i32 {
      %d0 = ttpg.warp_group_dot %buf, %b0, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      ttg.local_store %new_a, %buf : tensor<64x64xf8E4M3FN, #blocked_a> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable>
      %d1 = ttpg.warp_group_dot %buf, %b1, %zero {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %sum = arith.addf %d0, %d1 : tensor<64x16xf32, #mma>
      tt.store %out, %sum : tensor<64x16x!tt.ptr<f32>, #mma>
      scf.yield
    }
    tt.return
  }

  // Standard cross-iteration async GEMM pipelining remains unchanged.
  // CHECK-LABEL: tt.func @cross_iter_async_gemm_unchanged
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot {{.*}}isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // CHECK: scf.yield
  // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // HOIST-LABEL: tt.func @cross_iter_async_gemm_unchanged
  tt.func @cross_iter_async_gemm_unchanged(
      %a: !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>,
      %n: i32) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma>) : i32 {
      %d = ttpg.warp_group_dot %a, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      scf.yield %d : tensor<64x16xf32, #mma>
    }
    tt.return %res : tensor<64x16xf32, #mma>
  }
}
