// RUN: triton-opt %s -split-input-file --tritonppugpu-accelerate-matmul | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonppugpu-accelerate-matmul -tritongpu-remove-layout-conversions -tritongpu-optimize-dot-operands -triton-loop-aware-cse -canonicalize -tritongpu-combine-tensor-select-and-if -tritongpu-assign-latencies=num-stages=3 -tritongpu-schedule-loops -tritongpu-pipeline=num-stages=3 -triton-ppu-hoist-transposed-8bit-unpermute | FileCheck %s --check-prefix=PIPE

#blocked_kv = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_q = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_p = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: #[[MMA:.*]] = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]
// CHECK-DAG: #[[SHMEM_ROW:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
// CHECK-DAG: #[[SHMEM_COL:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
// PIPE-LABEL: tt.func @shared_fp8_ss_and_transposed_rs_straightline
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @shared_fp8_ss_and_transposed_rs_straightline
  // CHECK: %[[KV:.*]] = tt.load %arg0
  // CHECK-NEXT: %[[KV_SMEM:.*]] = ttg.local_alloc %[[KV]] : (tensor<64x64xf8E4M3FN, #blocked{{.*}}>) -> !ttg.memdesc<64x64xf8E4M3FN, #[[SHMEM_ROW]], #smem>
  // CHECK-NOT: ttg.local_alloc %[[KV]]
  // CHECK: ttpg.warp_group_dot %[[KV_SMEM]], {{.*}} : !ttg.memdesc<64x64xf8E4M3FN, #[[SHMEM_ROW]], #smem> * !ttg.memdesc<64x16xf8E4M3FN, #[[SHMEM_COL]], #smem> -> tensor<64x16xf32, #[[MMA]]>
  // CHECK: %[[KV_TRANS:.*]] = ttg.memdesc_trans %[[KV_SMEM]] {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #[[SHMEM_ROW]], #smem> -> !ttg.memdesc<64x64xf8E4M3FN, #[[SHMEM_COL]], #smem>
  // CHECK: %[[KV_REG:.*]] = ttg.local_load %[[KV_TRANS]] : !ttg.memdesc<64x64xf8E4M3FN, #[[SHMEM_COL]], #smem> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #[[MMA]], kWidth = 4}>>
  // CHECK: ttpg.warp_group_dot %[[KV_REG]], {{.*}} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #[[MMA]], kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #[[SHMEM_COL]], #smem> -> tensor<64x16xf32, #[[MMA]]>
  tt.func @shared_fp8_ss_and_transposed_rs_straightline(
      %kv_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %q_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_q>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %kv = tt.load %kv_ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
    %q = tt.load %q_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_q>
    %kv_a = ttg.convert_layout %kv : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %q_b = ttg.convert_layout %q : tensor<64x16xf8E4M3FN, #blocked_q> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %scores = tt.dot %kv_a, %q_b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
    %p = tt.fp_to_fp %scores, rounding = rtne : tensor<64x16xf32, #blocked_out> -> tensor<64x16xf8E4M3FN, #blocked_out>
    %p_col = ttg.convert_layout %p : tensor<64x16xf8E4M3FN, #blocked_out> -> tensor<64x16xf8E4M3FN, #blocked_p>
    %p_b = ttg.convert_layout %p_col : tensor<64x16xf8E4M3FN, #blocked_p> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %kv_t = tt.trans %kv {order = array<i32: 1, 0>} : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>>
    %kv_ta = ttg.convert_layout %kv_t : tensor<64x64xf8E4M3FN, #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %out = tt.dot %kv_ta, %p_b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
    tt.store %out_ptr, %out : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_kv = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_1d_r = #ttg.slice<{dim = 1, parent = #blocked_kv}>
#blocked_1d_c = #ttg.slice<{dim = 0, parent = #blocked_kv}>
#blocked_q = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_p = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-LABEL: tt.func @pipelined_fp8_qk_sync_and_pv_transposed_rs
// PIPE-LABEL: tt.func @pipelined_fp8_qk_sync_and_pv_transposed_rs
// PIPE: ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, {{.*}}, mutable>
// PIPE-NOT: !ttg.memdesc<3x64x64xf8E4M3FN
// PIPE: ttg.async_copy_global_to_local
// PIPE: scf.for
// PIPE:   ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xf8E4M3FN
// PIPE:   ttg.local_load %{{.*}} {ppu.permuted_nonk} : !ttg.memdesc<64x64xf8E4M3FN
// PIPE:   ttpg.warp_group_dot %{{.*}}, %{{.*}} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0
// PIPE:   ttg.async_copy_global_to_local
// PIPE:   scf.yield
// PIPE: ttpg.unpermute_mma_rows
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @pipelined_fp8_qk_sync_and_pv_transposed_rs(
      %kv_base: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
      %q_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_q>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant dense<64> : tensor<64x1xi32, #blocked_kv>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_r>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_c>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #blocked_1d_r> -> tensor<64x1xi32, #blocked_kv>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #blocked_1d_c> -> tensor<1x64xi32, #blocked_kv>
    %rs = arith.muli %r2, %c64 : tensor<64x1xi32, #blocked_kv>
    %rb = tt.broadcast %rs : tensor<64x1xi32, #blocked_kv> -> tensor<64x64xi32, #blocked_kv>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked_kv> -> tensor<64x64xi32, #blocked_kv>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked_kv>
    %base_splat = tt.splat %kv_base : !tt.ptr<f8E4M3FN> -> tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
    %init_ptr = tt.addptr %base_splat, %offs : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
    %step_splat = arith.constant dense<4096> : tensor<64x64xi32, #blocked_kv>
    %q = tt.load %q_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_q>
    %q_b = ttg.convert_layout %q : tensor<64x16xf8E4M3FN, #blocked_q> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero, %ptr = %init_ptr) -> (tensor<64x16xf32, #blocked_out>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>) : i32 {
      %kv = tt.load %ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
      %kv_a = ttg.convert_layout %kv : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
      %scores = tt.dot %kv_a, %q_b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      %p = tt.fp_to_fp %scores, rounding = rtne : tensor<64x16xf32, #blocked_out> -> tensor<64x16xf8E4M3FN, #blocked_out>
      %p_col = ttg.convert_layout %p : tensor<64x16xf8E4M3FN, #blocked_out> -> tensor<64x16xf8E4M3FN, #blocked_p>
      %p_b = ttg.convert_layout %p_col : tensor<64x16xf8E4M3FN, #blocked_p> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
      %kv_t = tt.trans %kv {order = array<i32: 1, 0>} : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>>
      %kv_ta = ttg.convert_layout %kv_t : tensor<64x64xf8E4M3FN, #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
      %next_acc = tt.dot %kv_ta, %p_b, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      %next_ptr = tt.addptr %ptr, %step_splat : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
      scf.yield %next_acc, %next_ptr : tensor<64x16xf32, #blocked_out>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
    }
    tt.store %out_ptr, %res#0 : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_col_a = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_row_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_col_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: #[[MMA_COL:.*]] = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]
// CHECK-DAG: #[[SHMEM_COL2:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
// CHECK-DAG: #[[SHMEM_ROW2:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
// PIPE-LABEL: tt.func @col_major_fp8_rs_and_transposed_col_major_ss
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @col_major_fp8_rs_and_transposed_col_major_ss
  // CHECK: %[[A:.*]] = tt.load %arg0
  // CHECK: %[[A_SMEM:.*]] = ttg.local_alloc %[[A]] : (tensor<64x64xf8E5M2, #blocked{{.*}}>) -> !ttg.memdesc<64x64xf8E5M2, #[[SHMEM_COL2]], #smem>
  // CHECK: %[[A_REG:.*]] = ttg.local_load %[[A_SMEM]] : !ttg.memdesc<64x64xf8E5M2, #[[SHMEM_COL2]], #smem> -> tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #[[MMA_COL]], kWidth = 4}>>
  // CHECK: ttpg.warp_group_dot %[[A_REG]], {{.*}} -> tensor<64x16xf32, #[[MMA_COL]]>
  // Transposing a column-major load produces row-major order {1, 0}, which
  // SS-WGMMA supports natively without RS-WGMMA local_load.
  // CHECK-NOT: ttg.local_load
  // CHECK: ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xf8E5M2, #[[SHMEM_ROW2]], #smem>
  tt.func @col_major_fp8_rs_and_transposed_col_major_ss(
      %a_ptr: tensor<64x64x!tt.ptr<f8E5M2>, #blocked_col_a>,
      %b_ptr: tensor<64x16x!tt.ptr<f8E5M2>, #blocked_col_b>,
      %c_ptr: tensor<64x64x!tt.ptr<f8E5M2>, #blocked_col_a>,
      %out0: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %out1: tensor<64x16x!tt.ptr<f32>, #blocked_out>) {
    %zf = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %a = tt.load %a_ptr : tensor<64x64x!tt.ptr<f8E5M2>, #blocked_col_a>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E5M2>, #blocked_col_b>
    %aa = ttg.convert_layout %a : tensor<64x64xf8E5M2, #blocked_col_a> -> tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %bb = ttg.convert_layout %b : tensor<64x16xf8E5M2, #blocked_col_b> -> tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %r0 = tt.dot %aa, %bb, %zf {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
    tt.store %out0, %r0 : tensor<64x16x!tt.ptr<f32>, #blocked_out>

    %c = tt.load %c_ptr : tensor<64x64x!tt.ptr<f8E5M2>, #blocked_col_a>
    %ct = tt.trans %c {order = array<i32: 1, 0>} : tensor<64x64xf8E5M2, #blocked_col_a> -> tensor<64x64xf8E5M2, #blocked_row_a>
    %ca = ttg.convert_layout %ct : tensor<64x64xf8E5M2, #blocked_row_a> -> tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %r1 = tt.dot %ca, %bb, %zf {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
    tt.store %out1, %r1 : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_gemm_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_1d_r = #ttg.slice<{dim = 1, parent = #blocked_gemm_a}>
#blocked_1d_c = #ttg.slice<{dim = 0, parent = #blocked_gemm_a}>
#blocked_gemm_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// Cross-iteration async SS-WGMMA GEMM must still retain its extra (3rd) buffer
// at num_stages = 3 so cp.async does not clobber SMEM while WGMMA is in flight.
// CHECK-LABEL: tt.func @pipelined_async_ss_wgmma_keeps_extra_buffer
// PIPE-LABEL: tt.func @pipelined_async_ss_wgmma_keeps_extra_buffer
// PIPE: ttg.local_alloc : () -> !ttg.memdesc<3x64x64xf8E4M3FN, {{.*}}, mutable>
// PIPE: ttpg.warp_group_dot_wait {{.*}}pendings = 1 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @pipelined_async_ss_wgmma_keeps_extra_buffer(
      %a_base: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_gemm_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant dense<64> : tensor<64x1xi32, #blocked_gemm_a>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_r>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_c>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #blocked_1d_r> -> tensor<64x1xi32, #blocked_gemm_a>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #blocked_1d_c> -> tensor<1x64xi32, #blocked_gemm_a>
    %rs = arith.muli %r2, %c64 : tensor<64x1xi32, #blocked_gemm_a>
    %rb = tt.broadcast %rs : tensor<64x1xi32, #blocked_gemm_a> -> tensor<64x64xi32, #blocked_gemm_a>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked_gemm_a> -> tensor<64x64xi32, #blocked_gemm_a>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked_gemm_a>
    %base_splat = tt.splat %a_base : !tt.ptr<f8E4M3FN> -> tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_gemm_a>
    %init_ptr = tt.addptr %base_splat, %offs : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_gemm_a>, tensor<64x64xi32, #blocked_gemm_a>
    %step_splat = arith.constant dense<4096> : tensor<64x64xi32, #blocked_gemm_a>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_gemm_b>
    %b_op = ttg.convert_layout %b : tensor<64x16xf8E4M3FN, #blocked_gemm_b> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %res:3 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero, %ptr = %init_ptr, %tiles = %c0) -> (tensor<64x16xf32, #blocked_out>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_gemm_a>, i32) : i32 {
      %a = tt.load %ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_gemm_a>
      %a_op = ttg.convert_layout %a : tensor<64x64xf8E4M3FN, #blocked_gemm_a> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
      %next_acc = tt.dot %a_op, %b_op, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      %is_last = arith.cmpi eq, %iv, %c0 : i32
      %yield_acc, %inc, %side = scf.if %is_last -> (tensor<64x16xf32, #blocked_out>, i32, tensor<64x16xf32, #blocked_out>) {
        %view = ttg.convert_layout %next_acc : tensor<64x16xf32, #blocked_out> -> tensor<64x16xf32, #blocked_out>
        tt.store %out_ptr, %view : tensor<64x16x!tt.ptr<f32>, #blocked_out>
        scf.yield %zero, %c1, %view : tensor<64x16xf32, #blocked_out>, i32, tensor<64x16xf32, #blocked_out>
      } else {
        scf.yield %next_acc, %c0, %zero : tensor<64x16xf32, #blocked_out>, i32, tensor<64x16xf32, #blocked_out>
      }
      %side_use = arith.addf %side, %zero : tensor<64x16xf32, #blocked_out>
      tt.store %out_ptr, %side_use : tensor<64x16x!tt.ptr<f32>, #blocked_out>
      %next_tiles = arith.addi %tiles, %inc : i32
      %next_ptr = tt.addptr %ptr, %step_splat : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_gemm_a>, tensor<64x64xi32, #blocked_gemm_a>
      scf.yield %yield_acc, %next_ptr, %next_tiles : tensor<64x16xf32, #blocked_out>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_gemm_a>, i32
    }
    tt.store %out_ptr, %res#0 : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_ws_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_ws_at = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_ws_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// Warp-specialized functions partition WGMMA operands directly from SMEM and
// must not rewrite operand A into a `ttg.local_load` RS-WGMMA operand.
// PIPE-LABEL: tt.func @warp_specialize_skips_transposed_8bit_rs_wgmma
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @warp_specialize_skips_transposed_8bit_rs_wgmma
  // CHECK-NOT: ttg.local_load
  // CHECK: ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xf8E4M3FN
  tt.func @warp_specialize_skips_transposed_8bit_rs_wgmma(
      %a_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_ws_a>,
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_ws_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #blocked_out>) : i32 {
      %a = tt.load %a_ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_ws_a>
      %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_ws_b>
      %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x64xf8E4M3FN, #blocked_ws_a> -> tensor<64x64xf8E4M3FN, #blocked_ws_at>
      %aa = ttg.convert_layout %at : tensor<64x64xf8E4M3FN, #blocked_ws_at> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
      %bb = ttg.convert_layout %b : tensor<64x16xf8E4M3FN, #blocked_ws_b> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
      %next = tt.dot %aa, %bb, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      scf.yield %next : tensor<64x16xf32, #blocked_out>
    } {tt.warp_specialize}
    tt.store %out_ptr, %res : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_bf16 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_bf16_t = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// PIPE-LABEL: tt.func @bf16_transpose_stays_ss_wgmma
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @bf16_transpose_stays_ss_wgmma
  // CHECK-NOT: ttg.local_load
  // CHECK: ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xbf16
  tt.func @bf16_transpose_stays_ss_wgmma(
      %a_ptr: tensor<64x64x!tt.ptr<bf16>, #blocked_bf16>,
      %b_ptr: tensor<64x16x!tt.ptr<bf16>, #blocked_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %a = tt.load %a_ptr : tensor<64x64x!tt.ptr<bf16>, #blocked_bf16>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<bf16>, #blocked_b>
    %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked_bf16> -> tensor<64x64xbf16, #blocked_bf16_t>
    %aa = ttg.convert_layout %at : tensor<64x64xbf16, #blocked_bf16_t> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %bb = ttg.convert_layout %b : tensor<64x16xbf16, #blocked_b> -> tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %r = tt.dot %aa, %bb, %zero : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
    tt.store %out_ptr, %r : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_kv = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_kv_t = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_row = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

// An existing local_alloc whose memdesc view is explicitly deallocated must not
// be reused by a subsequent WGMMA operand.
// PIPE-LABEL: tt.func @deallocated_view_not_reused
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @deallocated_view_not_reused
  // CHECK: %[[KV:.*]] = tt.load %arg0
  // CHECK: %[[NEW_SMEM:.*]] = ttg.local_alloc %[[KV]]
  // CHECK: %[[OLD_SMEM:.*]] = ttg.local_alloc %[[KV]]
  // CHECK: %[[OLD_T:.*]] = ttg.memdesc_trans %[[OLD_SMEM]]
  // CHECK: ttg.local_dealloc %[[OLD_T]]
  // CHECK: %[[NEW_T:.*]] = ttg.memdesc_trans %[[NEW_SMEM]]
  // CHECK: ttg.local_load %[[NEW_T]]
  tt.func @deallocated_view_not_reused(
      %kv_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>,
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %kv = tt.load %kv_ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
    %existing = ttg.local_alloc %kv : (tensor<64x64xf8E4M3FN, #blocked_kv>) -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>
    %existing_t = ttg.memdesc_trans %existing {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem>
    ttg.local_dealloc %existing_t : !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>
    %kv_t = tt.trans %kv {order = array<i32: 1, 0>} : tensor<64x64xf8E4M3FN, #blocked_kv> -> tensor<64x64xf8E4M3FN, #blocked_kv_t>
    %kv_ta = ttg.convert_layout %kv_t : tensor<64x64xf8E4M3FN, #blocked_kv_t> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %b_op = ttg.convert_layout %b : tensor<64x16xf8E4M3FN, #blocked_b> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %out = tt.dot %kv_ta, %b_op, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
    tt.store %out_ptr, %out : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_at = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// FP8/F32 with K=64 and maxNumImpreciseAcc=32 must stay on SS-WGMMA so
// splitRSDot does not produce a K=32 sub-dot with maxNumImpreciseAcc=0.
// PIPE-LABEL: tt.func @limited_imprecise_acc_fp8_stays_ss
// PIPE-NOT: ttg.local_load
// PIPE: ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xf8E4M3FN
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @limited_imprecise_acc_fp8_stays_ss
  // CHECK-NOT: ttg.local_load
  // CHECK: ttpg.warp_group_dot %{{.*}}, %{{.*}}, %{{.*}} {inputPrecision = 0 : i32, maxNumImpreciseAcc = 32 : i32} : !ttg.memdesc<64x64xf8E4M3FN
  tt.func @limited_imprecise_acc_fp8_stays_ss(
      %a_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>,
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>
    %b_op = ttg.convert_layout %b : tensor<64x16xf8E4M3FN, #blocked_b> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #blocked_out>) : i32 {
      %a = tt.load %a_ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
      %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x64xf8E4M3FN, #blocked_a> -> tensor<64x64xf8E4M3FN, #blocked_at>
      %aa = ttg.convert_layout %at : tensor<64x64xf8E4M3FN, #blocked_at> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
      %next = tt.dot %aa, %b_op, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 32 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      scf.yield %next : tensor<64x16xf32, #blocked_out>
    }
    tt.store %out_ptr, %res : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_at = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// Loop-invariant transposed 8-bit operand A stays on SS-WGMMA so it can be
// staged once outside the loop instead of repeating ttg.local_load every iter.
// PIPE-LABEL: tt.func @loop_invariant_transposed_8bit_stays_ss
// PIPE: scf.for
// PIPE-NOT: ttg.local_load
// PIPE: ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xf8E4M3FN
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @loop_invariant_transposed_8bit_stays_ss
  // CHECK: ttg.local_alloc
  // CHECK: scf.for
  // CHECK-NOT: ttg.local_load
  // CHECK: ttpg.warp_group_dot %{{.*}}, %{{.*}} : !ttg.memdesc<64x64xf8E4M3FN
  tt.func @loop_invariant_transposed_8bit_stays_ss(
      %a_ptr: tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>,
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %a = tt.load %a_ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
    %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x64xf8E4M3FN, #blocked_a> -> tensor<64x64xf8E4M3FN, #blocked_at>
    %aa = ttg.convert_layout %at : tensor<64x64xf8E4M3FN, #blocked_at> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #blocked_out>) : i32 {
      %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>
      %bb = ttg.convert_layout %b : tensor<64x16xf8E4M3FN, #blocked_b> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
      %next = tt.dot %aa, %bb, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      scf.yield %next : tensor<64x16xf32, #blocked_out>
    }
    tt.store %out_ptr, %res : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_1d_r = #ttg.slice<{dim = 1, parent = #blocked_a}>
#blocked_1d_c = #ttg.slice<{dim = 0, parent = #blocked_a}>
#blocked_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared_row = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

// A WGMMA nested inside scf.if is not visited by asyncLaunchDotsPPU, so its
// SMEM operand must conservatively retain the extra multi-buffer stage.
// CHECK-LABEL: tt.func @nested_if_async_wgmma_keeps_extra_buffer
// PIPE-LABEL: tt.func @nested_if_async_wgmma_keeps_extra_buffer
// PIPE: ttg.local_alloc : () -> !ttg.memdesc<3x64x64xf8E4M3FN, {{.*}}, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @nested_if_async_wgmma_keeps_extra_buffer(
      %a_base: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant dense<64> : tensor<64x1xi32, #blocked_a>
    %zero_mma = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %one_mma = arith.constant dense<1.000000e+00> : tensor<64x16xf32, #mma>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_r>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_c>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #blocked_1d_r> -> tensor<64x1xi32, #blocked_a>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #blocked_1d_c> -> tensor<1x64xi32, #blocked_a>
    %rs = arith.muli %r2, %c64 : tensor<64x1xi32, #blocked_a>
    %rb = tt.broadcast %rs : tensor<64x1xi32, #blocked_a> -> tensor<64x64xi32, #blocked_a>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked_a> -> tensor<64x64xi32, #blocked_a>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked_a>
    %base_splat = tt.splat %a_base : !tt.ptr<f8E4M3FN> -> tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
    %init_ptr = tt.addptr %base_splat, %offs : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>, tensor<64x64xi32, #blocked_a>
    %step_splat = arith.constant dense<4096> : tensor<64x64xi32, #blocked_a>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>
    %b_smem = ttg.local_alloc %b : (tensor<64x16xf8E4M3FN, #blocked_b>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero_mma, %ptr = %init_ptr) -> (tensor<64x16xf32, #mma>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>) : i32 {
      %a = tt.load %ptr {tt.latency = 2 : i32} : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
      %a_smem = ttg.local_alloc %a : (tensor<64x64xf8E4M3FN, #blocked_a>) -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>
      %cond = arith.cmpi ne, %iv, %c0 : i32
      %branch = scf.if %cond -> (tensor<64x16xf32, #mma>) {
        %d = ttpg.warp_group_dot %a_smem, %b_smem, %acc {isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
        %w = ttpg.warp_group_dot_wait %d {pendings = 1 : i32} : tensor<64x16xf32, #mma>
        scf.yield %w : tensor<64x16xf32, #mma>
      } else {
        scf.yield %acc : tensor<64x16xf32, #mma>
      }
      %next_acc = arith.addf %branch, %one_mma : tensor<64x16xf32, #mma>
      %next_ptr = tt.addptr %ptr, %step_splat : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>, tensor<64x64xi32, #blocked_a>
      scf.yield %next_acc, %next_ptr : tensor<64x16xf32, #mma>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
    }
    %out = ttg.convert_layout %res#0 : tensor<64x16xf32, #mma> -> tensor<64x16xf32, #blocked_out>
    tt.store %out_ptr, %out : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_a = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_1d_r = #ttg.slice<{dim = 1, parent = #blocked_a}>
#blocked_1d_c = #ttg.slice<{dim = 0, parent = #blocked_a}>
#blocked_b = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

// A yielded arith.select on a WGMMA result can be folded away by resolveMaskOp
// before asyncLaunchDotsPPU, so conservatively retain the extra SMEM buffer.
// CHECK-LABEL: tt.func @yielded_select_wgmma_keeps_extra_buffer
// PIPE-LABEL: tt.func @yielded_select_wgmma_keeps_extra_buffer
// PIPE: ttg.local_alloc : () -> !ttg.memdesc<3x64x64xf8E4M3FN, {{.*}}, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @yielded_select_wgmma_keeps_extra_buffer(
      %a_base: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
      %b_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant dense<64> : tensor<64x1xi32, #blocked_a>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked_out>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_r>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_c>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #blocked_1d_r> -> tensor<64x1xi32, #blocked_a>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #blocked_1d_c> -> tensor<1x64xi32, #blocked_a>
    %rs = arith.muli %r2, %c64 : tensor<64x1xi32, #blocked_a>
    %rb = tt.broadcast %rs : tensor<64x1xi32, #blocked_a> -> tensor<64x64xi32, #blocked_a>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked_a> -> tensor<64x64xi32, #blocked_a>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked_a>
    %base_splat = tt.splat %a_base : !tt.ptr<f8E4M3FN> -> tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
    %init_ptr = tt.addptr %base_splat, %offs : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>, tensor<64x64xi32, #blocked_a>
    %step_splat = arith.constant dense<4096> : tensor<64x64xi32, #blocked_a>
    %b = tt.load %b_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_b>
    %b_op = ttg.convert_layout %b : tensor<64x16xf8E4M3FN, #blocked_b> -> tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero, %ptr = %init_ptr) -> (tensor<64x16xf32, #blocked_out>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>) : i32 {
      %a = tt.load %ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
      %a_op = ttg.convert_layout %a : tensor<64x64xf8E4M3FN, #blocked_a> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>>
      %dot = tt.dot %a_op, %b_op, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #blocked_out}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #blocked_out}>> -> tensor<64x16xf32, #blocked_out>
      %cond = arith.cmpi ne, %iv, %c0 : i32
      %sel = arith.select %cond, %dot, %zero : tensor<64x16xf32, #blocked_out>
      %next_ptr = tt.addptr %ptr, %step_splat : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>, tensor<64x64xi32, #blocked_a>
      scf.yield %sel, %next_ptr : tensor<64x16xf32, #blocked_out>, tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_a>
    }
    tt.store %out_ptr, %res#0 : tensor<64x16x!tt.ptr<f32>, #blocked_out>
    tt.return
  }
}

// -----

#blocked_kv = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_1d_r = #ttg.slice<{dim = 1, parent = #blocked_kv}>
#blocked_1d_c = #ttg.slice<{dim = 0, parent = #blocked_kv}>
#blocked_q = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked_out = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared_row = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_col = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

// When one SMEM allocation feeds synchronous consumers in stages 1 and 2
// (including through a memdesc_trans view), buffer sizing must cover the
// latest stage-2 consumer rather than only the earliest stage-1 consumer.
// CHECK-LABEL: tt.func @multistage_sync_dots_size_to_latest_consumer
// PIPE-LABEL: tt.func @multistage_sync_dots_size_to_latest_consumer
// PIPE: ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf8E4M3FN, {{.*}}, mutable>
// PIPE-NOT: !ttg.memdesc<1x64x64xf8E4M3FN
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @multistage_sync_dots_size_to_latest_consumer(
      %kv_base: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
      %q_ptr: tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_q>,
      %out_ptr: tensor<64x16x!tt.ptr<f32>, #blocked_out>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant dense<64> : tensor<64x1xi32, #blocked_kv>
    %zero_mma = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_r>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked_1d_c>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #blocked_1d_r> -> tensor<64x1xi32, #blocked_kv>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #blocked_1d_c> -> tensor<1x64xi32, #blocked_kv>
    %rs = arith.muli %r2, %c64 : tensor<64x1xi32, #blocked_kv>
    %rb = tt.broadcast %rs : tensor<64x1xi32, #blocked_kv> -> tensor<64x64xi32, #blocked_kv>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked_kv> -> tensor<64x64xi32, #blocked_kv>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked_kv>
    %base_splat = tt.splat %kv_base : !tt.ptr<f8E4M3FN> -> tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
    %init_ptr = tt.addptr %base_splat, %offs : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
    %step_splat = arith.constant dense<4096> : tensor<64x64xi32, #blocked_kv>
    %q = tt.load %q_ptr : tensor<64x16x!tt.ptr<f8E4M3FN>, #blocked_q>
    %q_smem = ttg.local_alloc %q : (tensor<64x16xf8E4M3FN, #blocked_q>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%ptr = %init_ptr) -> (tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>) : i32 {
      %kv = tt.load %ptr {tt.latency = 1 : i32} : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
      %kv_smem = ttg.local_alloc %kv : (tensor<64x64xf8E4M3FN, #blocked_kv>) -> !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem>
      %kv_t = ttg.memdesc_trans %kv_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem>
      %kv_reg = ttg.local_load %kv_t {tt.latency = 1 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_col, #smem> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %s1 = ttpg.warp_group_dot %kv_smem, %q_smem, %zero_mma {maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_row, #smem> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %s2 = ttpg.warp_group_dot %kv_reg, %q_smem, %s1 {maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_col, #smem> -> tensor<64x16xf32, #mma>
      %s2_out = ttg.convert_layout %s2 : tensor<64x16xf32, #mma> -> tensor<64x16xf32, #blocked_out>
      tt.store %out_ptr, %s2_out : tensor<64x16x!tt.ptr<f32>, #blocked_out>
      %next_ptr = tt.addptr %ptr, %step_splat : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>, tensor<64x64xi32, #blocked_kv>
      scf.yield %next_ptr : tensor<64x64x!tt.ptr<f8E4M3FN>, #blocked_kv>
    }
    tt.return
  }
}
