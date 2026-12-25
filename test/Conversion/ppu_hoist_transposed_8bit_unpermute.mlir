// RUN: triton-opt %s -split-input-file -triton-ppu-hoist-transposed-8bit-unpermute | FileCheck %s --check-prefix=PASS
// RUN: triton-opt %s -split-input-file -triton-ppu-hoist-transposed-8bit-unpermute -convert-scf-to-cf -allocate-shared-memory-ppu=compute-capability=90 -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=LLVM

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // PASS-LABEL: tt.func @hoist_wgmma_v4_fp8_rescale_loop
  // PASS: scf.for
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: scf.yield
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_wgmma_v4_fp8_rescale_loop
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM: ppu.prmt.b32
  // LLVM: ppu.prmt.b32
  // LLVM: ppu.prmt.b32
  // LLVM: ppu.prmt.b32
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: wgmma.mma_async
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  // LLVM: nvvm.shfl.sync idx
  tt.func @hoist_wgmma_v4_fp8_rescale_loop(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %alpha: tensor<1x16xf32, #mma>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma>) : i32 {
      %alpha_b = tt.broadcast %alpha : tensor<1x16xf32, #mma> -> tensor<64x16xf32, #mma>
      %scaled = arith.mulf %acc, %alpha_b : tensor<64x16xf32, #mma>
      %scaled_m1 = ttg.convert_layout %scaled : tensor<64x16xf32, #mma> -> tensor<64x16xf32, #mma1>
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot = ttpg.warp_group_dot %a_reg, %b, %scaled_m1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %waited = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      %next = ttg.convert_layout %waited : tensor<64x16xf32, #mma1> -> tensor<64x16xf32, #mma>
      scf.yield %next : tensor<64x16xf32, #mma>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // PASS-LABEL: tt.func @hoist_mma_v3_fp8_loop
  // PASS: scf.for
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: scf.yield
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_mma_v3_fp8_loop
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM: ppu.prmt.b32
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  // LLVM: nvvm.shfl.sync idx
  tt.func @hoist_mma_v3_fp8_loop(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %dot : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v2 = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // PPU0015 (MMA v2, ttg.target = "ppu:89") hoists cleanly.
  //
  // PASS-LABEL: tt.func @hoist_ppu0015_mma_v2_fp8_loop
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_ppu0015_mma_v2_fp8_loop
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  // LLVM: nvvm.shfl.sync idx
  tt.func @hoist_ppu0015_mma_v2_fp8_loop(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v2, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v2>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v2>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v2>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v2, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v2, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v2, kWidth = 4}>> -> tensor<64x16xf32, #mma_v2>
      scf.yield %dot : tensor<64x16xf32, #mma_v2>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v2>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Async WGMMA loop with in-loop pendings = 1 and post-loop pendings = 0:
  // ttpg.unpermute_mma_rows must be placed AFTER the post-loop wait 0 so
  // warp shuffles never race with in-flight wgmma.mma_async.
  //
  // PASS-LABEL: tt.func @hoist_wgmma_v4_async_post_loop_wait
  // PASS: scf.for
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
  // PASS: scf.yield
  // PASS: %[[WAITED:.*]] = ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // PASS-NEXT: ttpg.unpermute_mma_rows %[[WAITED]] : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_wgmma_v4_async_post_loop_wait
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: wgmma.wait_group.sync.aligned 0
  // LLVM: nvvm.shfl.sync bfly
  // LLVM: nvvm.shfl.sync idx
  tt.func @hoist_wgmma_v4_async_post_loop_wait(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w1 = ttpg.warp_group_dot_wait %dot {pendings = 1 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %w1 : tensor<64x16xf32, #mma1>
    }
    %waited = ttpg.warp_group_dot_wait %res {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
    tt.store %out, %waited : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Multi-dot pipelined WGMMA loop: acc0 uses wait {pendings = 1}, and a later
  // unconditional wait {pendings = 0} on acc1 drains the whole warpgroup queue
  // before scf.yield, so both acc0 and acc1 safely hoist at loop exit.
  //
  // PASS-LABEL: tt.func @hoist_wgmma_v4_multidot_inloop_zero_wait
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_wgmma_v4_multidot_inloop_zero_wait
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  tt.func @hoist_wgmma_v4_multidot_inloop_zero_wait(
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out0: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %out1: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %a1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %r0, %r1 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc0 = %zero, %acc1 = %zero) -> (tensor<64x16xf32, #mma1>, tensor<64x16xf32, #mma1>) : i32 {
      %a0_reg = ttg.local_load %a0 : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %d0 = ttpg.warp_group_dot %a0_reg, %b0, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %a1_reg = ttg.local_load %a1 : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %d1 = ttpg.warp_group_dot %a1_reg, %b1, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w0 = ttpg.warp_group_dot_wait %d0 {pendings = 1 : i32} : tensor<64x16xf32, #mma1>
      %w1 = ttpg.warp_group_dot_wait %d1 {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %w0, %w1 : tensor<64x16xf32, #mma1>, tensor<64x16xf32, #mma1>
    }
    tt.store %out0, %r0 : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.store %out1, %r1 : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Async WGMMA loop without post-loop wait 0 must not hoist.
  //
  // PASS-LABEL: tt.func @no_hoist_async_missing_post_loop_zero_wait
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_async_missing_post_loop_zero_wait
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_async_missing_post_loop_zero_wait(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w1 = ttpg.warp_group_dot_wait %dot {pendings = 1 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %w1 : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#blocked_ptr = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Regression: 2D !tt.ptr iter_arg alongside acc must not crash on
  // getElementTypeBitWidth() and must still hoist %acc.
  //
  // PASS-LABEL: tt.func @hoist_with_2d_ptr_iter_arg_no_crash
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_with_2d_ptr_iter_arg_no_crash
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  tt.func @hoist_with_2d_ptr_iter_arg_no_crash(
      %a_ptrs_init: tensor<64x32x!tt.ptr<f8E4M3FN>, #blocked_ptr>,
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c32 = arith.constant dense<32> : tensor<64x32xi32, #blocked_ptr>
    %a_smem = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res_ptrs, %res_acc = scf.for %iv = %c0 to %n step %c1 iter_args(%ptrs = %a_ptrs_init, %acc = %zero) -> (tensor<64x32x!tt.ptr<f8E4M3FN>, #blocked_ptr>, tensor<64x16xf32, #mma_v3>) : i32 {
      %a_val = tt.load %ptrs : tensor<64x32x!tt.ptr<f8E4M3FN>, #blocked_ptr>
      ttg.local_store %a_val, %a_smem : tensor<64x32xf8E4M3FN, #blocked_ptr> -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
      %a_reg = ttg.local_load %a_smem : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      %next_ptrs = tt.addptr %ptrs, %c32 : tensor<64x32x!tt.ptr<f8E4M3FN>, #blocked_ptr>, tensor<64x32xi32, #blocked_ptr>
      scf.yield %next_ptrs, %dot : tensor<64x32x!tt.ptr<f8E4M3FN>, #blocked_ptr>, tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res_acc : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Standalone permuted dot with single consumer inside elementwise add:
  // both %acc and %dot2 stay permuted and hoist cleanly.
  //
  // PASS-LABEL: tt.func @hoist_standalone_dot_single_use
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_standalone_dot_single_use
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  tt.func @hoist_standalone_dot_single_use(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot2 = tt.dot %a_reg, %b, %zero {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      %next = arith.addf %acc, %dot2 : tensor<64x16xf32, #mma_v3>
      scf.yield %next : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Standalone dot also has a side tt.store consumer: must NOT hoist or the
  // side store would observe row-permuted data.
  //
  // PASS-LABEL: tt.func @no_hoist_standalone_dot_side_consumer
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_standalone_dot_side_consumer
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_standalone_dot_side_consumer(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %aux: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot2 = tt.dot %a_reg, %b, %zero {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      tt.store %aux, %dot2 : tensor<64x16x!tt.ptr<f32>, #mma_v3>
      %next = arith.addf %acc, %dot2 : tensor<64x16xf32, #mma_v3>
      scf.yield %next : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Shared LHS across two eligible iter_args + diamond DAG on acc0:
  // both iter_args hoist together and tag the shared local_load once.
  //
  // PASS-LABEL: tt.func @hoist_shared_lhs_dual_acc_and_diamond
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_shared_lhs_dual_acc_and_diamond
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  tt.func @hoist_shared_lhs_dual_acc_and_diamond(
      %b0: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %b1: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out0: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %out1: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %half = arith.constant dense<5.000000e-01> : tensor<64x16xf32, #mma_v3>
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %r0, %r1 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc0 = %zero, %acc1 = %zero) -> (tensor<64x16xf32, #mma_v3>, tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %x = arith.mulf %acc0, %half : tensor<64x16xf32, #mma_v3>
      %y = arith.addf %acc0, %x : tensor<64x16xf32, #mma_v3>
      %d0 = tt.dot %a_reg, %b0, %y {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      %d1 = tt.dot %a_reg, %b1, %acc1 {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %d0, %d1 : tensor<64x16xf32, #mma_v3>, tensor<64x16xf32, #mma_v3>
    }
    tt.store %out0, %r0 : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.store %out1, %r1 : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // 16-bit (f16) accumulator: hoists and packs adjacent N columns into
  // vector<2xf16> -> i32 to halve post-loop shuffles.
  //
  // PASS-LABEL: tt.func @hoist_mma_v3_f16_acc_loop
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf16, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_mma_v3_f16_acc_loop
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: llvm.bitcast {{.*}} : vector<2xf16> to i32
  // LLVM-COUNT-2: nvvm.shfl.sync bfly
  // LLVM: llvm.bitcast {{.*}} : i32 to vector<2xf16>
  // LLVM-NOT: nvvm.shfl.sync
  tt.func @hoist_mma_v3_f16_acc_loop(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f16>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf16, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf16, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf16, #mma_v3>
      scf.yield %dot : tensor<64x16xf16, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f16>, #mma_v3>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: non-M-uniform init prevents hoisting.
  //
  // PASS-LABEL: tt.func @no_hoist_non_uniform_init
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_non_uniform_init
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_non_uniform_init(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %init: tensor<64x16xf32, #mma1>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %waited = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %waited : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared_nt = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: mixing a transposed-8bit dot and an SS dot on the same acc.
  //
  // PASS-LABEL: tt.func @no_hoist_mixed_transposed_and_ss_dot
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_mixed_transposed_and_ss_dot
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_mixed_transposed_and_ss_dot(
      %a_ss: !ttg.memdesc<64x64xf8E4M3FN, #shared_nt, #smem, mutable>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot1 = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w1 = ttpg.warp_group_dot_wait %dot1 {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      %dot2 = ttpg.warp_group_dot %a_ss, %b, %w1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : !ttg.memdesc<64x64xf8E4M3FN, #shared_nt, #smem, mutable> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w2 = ttpg.warp_group_dot_wait %dot2 {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %w2 : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: non-M-uniform bias added inside the loop.
  //
  // PASS-LABEL: tt.func @no_hoist_non_uniform_bias
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_non_uniform_bias
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_non_uniform_bias(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %bias: tensor<64x16xf32, #mma1>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      %biased = arith.addf %w, %bias : tensor<64x16xf32, #mma1>
      scf.yield %biased : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: M-dimension tt.reduce inside the loop.
  //
  // PASS-LABEL: tt.func @no_hoist_m_reduce
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_m_reduce
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_m_reduce(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %dot = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      %red = "tt.reduce"(%w) <{axis = 1 : i32}> ({
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        tt.reduce.return %sum : f32
      }) : (tensor<64x16xf32, #mma1>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %exp = tt.expand_dims %red {axis = 1 : i32} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma1}>> -> tensor<64x1xf32, #mma1>
      %bcast = tt.broadcast %exp : tensor<64x1xf32, #mma1> -> tensor<64x16xf32, #mma1>
      %next = arith.addf %w, %bcast : tensor<64x16xf32, #mma1>
      scf.yield %next : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: elementwise_inline_asm (even with pure = true) must not be
  // treated as M-uniform or row-permutation equivariant.
  //
  // PASS-LABEL: tt.func @no_hoist_pure_elementwise_inline_asm
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_pure_elementwise_inline_asm
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_pure_elementwise_inline_asm(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      %asm = tt.elementwise_inline_asm "mov.b32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %dot : tensor<64x16xf32, #mma_v3> -> tensor<64x16xf32, #mma_v3>
      scf.yield %asm : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: local_load defined outside scf.for must not be hoisted.
  //
  // PASS-LABEL: tt.func @no_hoist_loop_invariant_load
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_loop_invariant_load
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_loop_invariant_load(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %dot : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: local_alloc with alignment = 8 cannot prove 16B base alignment,
  // so hoisting stays in sync with lowerPPUTransposed8BitLdMatrix and skips it.
  //
  // PASS-LABEL: tt.func @no_hoist_align8_local_alloc
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_align8_local_alloc
  // LLVM-NOT: ppu.ldmatrix
  // LLVM-NOT: ppu.prmt.b32
  tt.func @no_hoist_align8_local_alloc(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc {alignment = 8 : i32} : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %dot : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: non-multiple-of-16 alignment (24) cannot prove 16B base
  // alignment once allocated after a 16B buffer, so hoisting must skip it.
  //
  // PASS-LABEL: tt.func @no_hoist_align24_local_alloc
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_align24_local_alloc
  // LLVM-NOT: ppu.ldmatrix
  // LLVM-NOT: ppu.prmt.b32
  tt.func @no_hoist_align24_local_alloc(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %pad = ttg.local_alloc : () -> !ttg.memdesc<1x16xf8E4M3FN, #shared_a, #smem, mutable>
    %a = ttg.local_alloc {alignment = 24 : i32} : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %dot : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Async %d0 is yielded directly without passing through a retiring wait op
  // or a post-loop wait 0, while %d1 is retired and SSA-tied by %w1 {0}:
  // only %d1 may hoist; %d0 must not hoist.
  //
  // PASS-LABEL: tt.func @no_hoist_async_untied_dot_inloop_wait
  // PASS: %[[L0:.*]] = ttg.local_load %{{.*}} : !ttg.memdesc<64x64xf8E4M3FN
  // PASS-NOT: ppu.permuted_nonk
  // PASS: ttpg.warp_group_dot %[[L0]]
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_async_untied_dot_inloop_wait
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM: nvvm.shfl.sync bfly
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_async_untied_dot_inloop_wait(
      %b0: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %b1: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out0: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %out1: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %a1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %r0, %r1 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc0 = %zero, %acc1 = %zero) -> (tensor<64x16xf32, #mma1>, tensor<64x16xf32, #mma1>) : i32 {
      %a0_reg = ttg.local_load %a0 : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %d0 = ttpg.warp_group_dot %a0_reg, %b0, %acc0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %a1_reg = ttg.local_load %a1 : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
      %d1 = ttpg.warp_group_dot %a1_reg, %b1, %acc1 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %w1 = ttpg.warp_group_dot_wait %d1 {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %d0, %w1 : tensor<64x16xf32, #mma1>, tensor<64x16xf32, #mma1>
    }
    tt.store %out0, %r0 : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.store %out1, %r1 : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // scf.if selecting a memdesc inside scf.for lowers via scf-to-cf to a
  // non-entry CFG block argument: both hoisting and MemoryOpToLLVM must agree
  // on 16B base alignment without hitting report_fatal_error.
  //
  // PASS-LABEL: tt.func @hoist_scf_if_memdesc_select
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_scf_if_memdesc_select
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: nvvm.shfl.sync bfly
  tt.func @hoist_scf_if_memdesc_select(
      %cond: i1,
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a0 = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %a1 = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_sel = scf.if %cond -> (!ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>) {
        scf.yield %a0 : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
      } else {
        scf.yield %a1 : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
      }
      %a_reg = ttg.local_load %a_sel : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %dot : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}


// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: lane-dependent scalar from elementwise_inline_asm splatted as
  // initializer is not M-uniform and must not hoist.
  //
  // PASS-LABEL: tt.func @no_hoist_lane_dependent_splat_init
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_lane_dependent_splat_init
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_lane_dependent_splat_init(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %lane_f = arith.sitofp %lane : i32 to f32
    %init = tt.splat %lane_f : f32 -> tensor<64x16xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      scf.yield %dot : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: lane-dependent scalar condition in arith.select inside the loop
  // is not M-uniform and must not hoist.
  //
  // PASS-LABEL: tt.func @no_hoist_lane_dependent_scalar_select
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_lane_dependent_scalar_select
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_lane_dependent_scalar_select(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %cond = arith.cmpi slt, %lane, %c16 : i32
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
      %sel = arith.select %cond, %dot, %zero : tensor<64x16xf32, #mma_v3>
      scf.yield %sel : tensor<64x16xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: unprofitable hoisting — MMA v3 A=64x32, D=64x256xf32, warps=[4,1],
  // 4 static iterations saves 24 shuffles/warp but adds 192 exit shuffles/warp.
  //
  // PASS-LABEL: tt.func @no_hoist_unprofitable_wide_n_4_iters
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_unprofitable_wide_n_4_iters
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_unprofitable_wide_n_4_iters(
      %b: tensor<32x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x256x!tt.ptr<f32>, #mma_v3>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x256xf32, #mma_v3>
    %res = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %zero) -> (tensor<64x256xf32, #mma_v3>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
      %dot = tt.dot %a_reg, %b, %acc {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x256xf32, #mma_v3>
      scf.yield %dot : tensor<64x256xf32, #mma_v3>
    }
    tt.store %out, %res : tensor<64x256x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>
#ll_reshape = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [8, 0, 0], [0, 0, 16], [0, 1, 0]], lane = [[0, 0, 4], [0, 0, 8], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[16, 0, 0], [32, 0, 0]], block = []}>
#ll_trans = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [8, 0, 0], [0, 16, 0], [0, 0, 1]], lane = [[0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[16, 0, 0], [32, 0, 0]], block = []}>
#ll_split = #ttg.linear<{register = [[0, 1], [0, 2], [8, 0], [0, 16]], lane = [[0, 4], [0, 8], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = []}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Async RS-WGMMA K=64 split chain (reshape -> trans -> split -> convert_layout)
  // produced by asyncLaunchDotsPPU hoists cleanly with post-loop wait 0.
  //
  // PASS-LABEL: tt.func @hoist_wgmma_v4_async_k64_split_chain
  // PASS: scf.for
  // PASS: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: tt.reshape
  // PASS: tt.trans
  // PASS: tt.split
  // PASS: ttpg.warp_group_dot {{.*}} isAsync = true
  // PASS: ttpg.warp_group_dot {{.*}} isAsync = true
  // PASS: %[[WAITED:.*]] = ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // PASS-NEXT: ttpg.unpermute_mma_rows %[[WAITED]] : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @hoist_wgmma_v4_async_k64_split_chain
  // LLVM: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // LLVM-NOT: nvvm.shfl.sync
  // LLVM: llvm.br ^bb1
  // LLVM: wgmma.wait_group.sync.aligned 0
  // LLVM: nvvm.shfl.sync bfly
  // LLVM: nvvm.shfl.sync idx
  tt.func @hoist_wgmma_v4_async_k64_split_chain(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %r = tt.reshape %a_reg : tensor<64x64xf8E4M3FN, #dot_a> -> tensor<64x2x32xf8E4M3FN, #ll_reshape>
      %t = tt.trans %r {order = array<i32: 0, 2, 1>} : tensor<64x2x32xf8E4M3FN, #ll_reshape> -> tensor<64x32x2xf8E4M3FN, #ll_trans>
      %s0, %s1 = tt.split %t : tensor<64x32x2xf8E4M3FN, #ll_trans> -> tensor<64x32xf8E4M3FN, #ll_split>
      %a0 = ttg.convert_layout %s0 : tensor<64x32xf8E4M3FN, #ll_split> -> tensor<64x32xf8E4M3FN, #dot_a>
      %a1 = ttg.convert_layout %s1 : tensor<64x32xf8E4M3FN, #ll_split> -> tensor<64x32xf8E4M3FN, #dot_a>
      %b0 = ttg.memdesc_subslice %b[0, 0] : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable, 64x16>
      %b1 = ttg.memdesc_subslice %b[32, 0] : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable, 64x16>
      %d0 = ttpg.warp_group_dot %a0, %b0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable, 64x16> -> tensor<64x16xf32, #mma1>
      %d1 = ttpg.warp_group_dot %a1, %b1, %d0 {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable, 64x16> -> tensor<64x16xf32, #mma1>
      %w1 = ttpg.warp_group_dot_wait %d1 {pendings = 1 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %w1 : tensor<64x16xf32, #mma1>
    }
    %waited = ttpg.warp_group_dot_wait %res {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
    tt.store %out, %waited : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>
#ll_reshape = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [8, 0, 0], [0, 0, 16], [0, 1, 0]], lane = [[0, 0, 4], [0, 0, 8], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[16, 0, 0], [32, 0, 0]], block = []}>
#ll_trans = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [8, 0, 0], [0, 16, 0], [0, 0, 1]], lane = [[0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[16, 0, 0], [32, 0, 0]], block = []}>
#ll_split = #ttg.linear<{register = [[0, 1], [0, 2], [8, 0], [0, 16]], lane = [[0, 4], [0, 8], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = []}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: split chain whose second half escapes to a side store must not
  // hoist.
  //
  // PASS-LABEL: tt.func @no_hoist_split_chain_side_consumer
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  //
  // LLVM-LABEL: llvm.func @no_hoist_split_chain_side_consumer
  // LLVM: nvvm.shfl.sync bfly
  tt.func @no_hoist_split_chain_side_consumer(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %side_out: tensor<64x32x!tt.ptr<f8E4M3FN>, #ll_split>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #dot_a>
      %r = tt.reshape %a_reg : tensor<64x64xf8E4M3FN, #dot_a> -> tensor<64x2x32xf8E4M3FN, #ll_reshape>
      %t = tt.trans %r {order = array<i32: 0, 2, 1>} : tensor<64x2x32xf8E4M3FN, #ll_reshape> -> tensor<64x32x2xf8E4M3FN, #ll_trans>
      %s0, %s1 = tt.split %t : tensor<64x32x2xf8E4M3FN, #ll_trans> -> tensor<64x32xf8E4M3FN, #ll_split>
      tt.store %side_out, %s1 : tensor<64x32x!tt.ptr<f8E4M3FN>, #ll_split>
      %a0 = ttg.convert_layout %s0 : tensor<64x32xf8E4M3FN, #ll_split> -> tensor<64x32xf8E4M3FN, #dot_a>
      %b0 = ttg.memdesc_subslice %b[0, 0] : !ttg.memdesc<64x16xf8E4M3FN, #shared_b, #smem, mutable> -> !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable, 64x16>
      %d0 = ttpg.warp_group_dot %a0, %b0, %acc {inputPrecision = 0 : i32, isAsync = true, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable, 64x16> -> tensor<64x16xf32, #mma1>
      %w = ttpg.warp_group_dot_wait %d0 {pendings = 0 : i32} : tensor<64x16xf32, #mma1>
      scf.yield %w : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}

// -----

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: a lane-varying predicate passed through cf.br to a non-entry
  // block argument is not CTA-uniform and must prevent hoisting.
  //
  // PASS-LABEL: tt.func public @no_hoist_cf_br_non_entry_arg
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_cf_br_non_entry_arg(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %c16 = arith.constant 16 : i32
    %pred = arith.cmpi slt, %lane, %c16 : i32
    cf.br ^bb1(%pred : i1)
  ^bb1(%p: i1):
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %sel = arith.select %p, %d, %zero : tensor<64x16xf32, #mma1>
      scf.yield %sel : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Negative: scalar parameter of a private/noinline callee may receive a
  // lane-varying value from its caller and must prevent hoisting.
  //
  // PASS-LABEL: tt.func private @no_hoist_noinline_callee_scalar_arg
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func private @no_hoist_noinline_callee_scalar_arg(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32, %cond: i1) attributes {noinline = true} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      %sel = arith.select %cond, %d, %zero : tensor<64x16xf32, #mma1>
      scf.yield %sel : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Negative: a lane-varying scalar splatted to 1x16 and broadcast to 64x16
  // must not bypass M-uniformity via the 1xN tensor shape shortcut.
  //
  // PASS-LABEL: tt.func public @no_hoist_splat_1xN_broadcast
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_splat_1xN_broadcast(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %lane_f = arith.sitofp %lane : i32 to f32
    %s1 = tt.splat %lane_f : f32 -> tensor<1x16xf32, #mma1>
    %bcast = tt.broadcast %s1 : tensor<1x16xf32, #mma1> -> tensor<64x16xf32, #mma1>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %bcast) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Negative: reducing a 1x16 splat(%laneid) along axis 0 performs no cross-M
  // lane synchronization and must not bypass M-uniformity.
  //
  // PASS-LABEL: tt.func public @no_hoist_reduce_1x16_laneid
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_reduce_1x16_laneid(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %lane_f = arith.sitofp %lane : i32 to f32
    %s1 = tt.splat %lane_f : f32 -> tensor<1x16xf32, #mma1>
    %red = "tt.reduce"(%s1) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %z = arith.addf %x, %y : f32
      tt.reduce.return %z : f32
    }) : (tensor<1x16xf32, #mma1>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
    %exp = tt.expand_dims %red {axis = 0 : i32} : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>> -> tensor<1x16xf32, #mma1>
    %bcast = tt.broadcast %exp : tensor<1x16xf32, #mma1> -> tensor<64x16xf32, #mma1>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %bcast) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Negative: tt.load on a 1x16 pointer tensor derived from %laneid must not
  // bypass M-uniformity.
  //
  // PASS-LABEL: tt.func public @no_hoist_load_1x16_laneid
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_load_1x16_laneid(
      %base: !tt.ptr<f32>,
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %p = tt.addptr %base, %lane : !tt.ptr<f32>, i32
    %ptrs = tt.splat %p : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>, #mma1>
    %v = tt.load %ptrs : tensor<1x16x!tt.ptr<f32>, #mma1>
    %bcast = tt.broadcast %v : tensor<1x16xf32, #mma1> -> tensor<64x16xf32, #mma1>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %bcast) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Negative: ttg.local_load on a 1x16 memdesc indexed by %laneid must not
  // bypass M-uniformity.
  //
  // PASS-LABEL: tt.func public @no_hoist_local_load_1x16_laneid
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_local_load_1x16_laneid(
      %buf: !ttg.memdesc<32x1x16xf32, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>, #smem, mutable>,
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %sub = ttg.memdesc_index %buf[%lane] : !ttg.memdesc<32x1x16xf32, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>, #smem, mutable> -> !ttg.memdesc<1x16xf32, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>, #smem, mutable>
    %v = ttg.local_load %sub : !ttg.memdesc<1x16xf32, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>, #smem, mutable> -> tensor<1x16xf32, #mma1>
    %bcast = tt.broadcast %v : tensor<1x16xf32, #mma1> -> tensor<64x16xf32, #mma1>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %bcast) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Negative: tt.reduce combine region capturing a lane-varying external scalar
  // must not be treated as M-uniform.
  //
  // PASS-LABEL: tt.func public @no_hoist_reduce_captures_laneid
  // PASS-NOT: ppu.permuted_nonk
  // PASS-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_reduce_captures_laneid(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %scores: tensor<64x16xf32, #mma1>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %lane_f = arith.sitofp %lane : i32 to f32
    %red = "tt.reduce"(%scores) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      %z = arith.addf %s, %lane_f : f32
      tt.reduce.return %z : f32
    }) : (tensor<64x16xf32, #mma1>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
    %exp = tt.expand_dims %red {axis = 0 : i32} : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>> -> tensor<1x16xf32, #mma1>
    %bcast = tt.broadcast %exp : tensor<1x16xf32, #mma1> -> tensor<64x16xf32, #mma1>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %bcast) -> (tensor<64x16xf32, #mma1>) : i32 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Positive: FlashMLA-style full axis-0 reduction + 1D iter_arg rescale
  // remains M-uniform and hoists the unpermute out of the K-loop.
  //
  // PASS-LABEL: tt.func public @hoist_reduce_axis0_rescale_loop
  // PASS: scf.for
  // PASS:   ttg.local_load {{.*}} {ppu.permuted_nonk}
  // PASS: ttpg.unpermute_mma_rows
  tt.func public @hoist_reduce_axis0_rescale_loop(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %scores: tensor<64x16xf32, #mma1>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) attributes {noinline = false} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %neg_inf = arith.constant dense<-1.000000e+09> : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
    %res:2 = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero, %m_i = %neg_inf) -> (tensor<64x16xf32, #mma1>, tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>) : i32 {
      %row_max = "tt.reduce"(%scores) <{axis = 0 : i32}> ({
      ^bb0(%x: f32, %y: f32):
        %mx = arith.maximumf %x, %y : f32
        tt.reduce.return %mx : f32
      }) : (tensor<64x16xf32, #mma1>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
      %m_new = arith.maximumf %m_i, %row_max : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
      %diff = arith.subf %m_i, %m_new : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
      %alpha = math.exp2 %diff : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
      %exp = tt.expand_dims %alpha {axis = 0 : i32} : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>> -> tensor<1x16xf32, #mma1>
      %bcast = tt.broadcast %exp : tensor<1x16xf32, #mma1> -> tensor<64x16xf32, #mma1>
      %scaled = arith.mulf %acc, %bcast : tensor<64x16xf32, #mma1>
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %scaled {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d, %m_new : tensor<64x16xf32, #mma1>, tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma1}>>
    }
    tt.store %out, %res#0 : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }
}
