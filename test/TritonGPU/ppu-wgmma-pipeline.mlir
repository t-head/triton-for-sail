// RUN: triton-opt %s -split-input-file -tritongpu-pipeline | FileCheck %s

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: scaled_only
  tt.func @scaled_only(
      %a: !ttg.memdesc<64x32xf8E4M3FN, #shared, #smem>,
      %b: !ttg.memdesc<32x64xf8E4M3FN, #shared, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>) -> tensor<64x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> tensor<64x64xf32, #mma> : i32 {
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
      %dot = ttpg.warp_group_dot_scaled %a scale %a_scale, %b scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared, #smem> -> tensor<64x64xf32, #mma>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      scf.yield %dot : tensor<64x64xf32, #mma>
    }
    // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
    tt.return %result : tensor<64x64xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#mma_scaled = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#shared_f16 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared_f8 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma_trans = #ttg.linear<{register = [[1, 0], [0, 8], [8, 0], [16, 0], [32, 0]], lane = [[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]], warp = [[0, 16], [0, 32]], block = []}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: mixed_dots
  tt.func @mixed_dots(
      %a: tensor<64x32xf16, #dot_a>,
      %b: !ttg.memdesc<32x64xf16, #shared_f16, #smem>,
      %scaled_a: !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem>,
      %scaled_b: !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>) -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %scaled_init = arith.constant dense<0.0> : tensor<64x64xf32, #mma_scaled>
    %result:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init, %scaled_acc = %scaled_init) -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>) : i32 {
      // CHECK-COUNT-2: ttpg.warp_group_dot {{.*}} {isAsync = true
      %dot = ttpg.warp_group_dot %a, %b, %acc {isAsync = false} : tensor<64x32xf16, #dot_a> * !ttg.memdesc<32x64xf16, #shared_f16, #smem> -> tensor<64x64xf32, #mma>
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 3 : i32}
      %scaled_dot = ttpg.warp_group_dot_scaled %scaled_a scale %a_scale, %scaled_b scale %b_scale, %scaled_acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem> -> tensor<64x64xf32, #mma_scaled>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      scf.yield %dot, %scaled_dot : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>
    }
    // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
    tt.return %result#0, %result#1 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>
  }

  // CHECK-LABEL: scaled_first
  tt.func @scaled_first(
      %a: tensor<64x32xf16, #dot_a>,
      %b: !ttg.memdesc<32x64xf16, #shared_f16, #smem>,
      %scaled_a: !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem>,
      %scaled_b: !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>) -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
    %scaled_init = arith.constant dense<0.0> : tensor<64x64xf32, #mma_scaled>
    %result:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%scaled_acc = %scaled_init, %acc = %init) -> (tensor<64x64xf32, #mma_scaled>, tensor<64x64xf32, #mma>) : i32 {
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      %scaled_dot = ttpg.warp_group_dot_scaled %scaled_a scale %a_scale, %scaled_b scale %b_scale, %scaled_acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem> -> tensor<64x64xf32, #mma_scaled>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      // CHECK: ttpg.warp_group_dot {{.*}} {isAsync = true
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 2 : i32}
      // CHECK: ttpg.warp_group_dot {{.*}} {isAsync = true
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 2 : i32}
      %dot = ttpg.warp_group_dot %a, %b, %acc {isAsync = false} : tensor<64x32xf16, #dot_a> * !ttg.memdesc<32x64xf16, #shared_f16, #smem> -> tensor<64x64xf32, #mma>
      scf.yield %scaled_dot, %dot : tensor<64x64xf32, #mma_scaled>, tensor<64x64xf32, #mma>
    }
    // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
    tt.return %result#1, %result#0 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma_scaled>
  }

  // CHECK-LABEL: noop_consumer
  tt.func @noop_consumer(
      %a: !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem>,
      %b: !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>,
      %out: !tt.ptr<f32>) -> tensor<64x64xf32, #mma_scaled> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma_scaled>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #mma_trans>
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> tensor<64x64xf32, #mma_scaled> : i32 {
      %cond = arith.cmpi slt, %i, %c4 : i32
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 1 : i32}
      %dot = ttpg.warp_group_dot_scaled %a scale %a_scale, %b scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem> -> tensor<64x64xf32, #mma_scaled>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      // CHECK: scf.if
      scf.if %cond {
        // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32, warpGroupLocal}
        // CHECK: tt.trans
        %transposed = tt.trans %dot {order = array<i32: 1, 0>} : tensor<64x64xf32, #mma_scaled> -> tensor<64x64xf32, #mma_trans>
        // CHECK: arith.addf
        %consumer = arith.addf %transposed, %transposed : tensor<64x64xf32, #mma_trans>
        tt.store %ptrs, %consumer : tensor<64x64x!tt.ptr<f32>, #mma_trans>
        scf.yield
      }
      scf.yield %dot : tensor<64x64xf32, #mma_scaled>
    }
    // CHECK: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
    tt.return %result : tensor<64x64xf32, #mma_scaled>
  }

  // CHECK-LABEL: no_loop_carried_result
  tt.func @no_loop_carried_result(
      %a: !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem>,
      %b: !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem>,
      %a_scale: tensor<64x1xi8, #blocked>,
      %b_scale: tensor<64x1xi8, #blocked>,
      %out: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %init = arith.constant dense<0.0> : tensor<64x64xf32, #mma_scaled>
    %one = arith.constant dense<1.0> : tensor<64x64xf32, #mma_scaled>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #mma_scaled>
    scf.for %i = %c0 to %c4 step %c1 : i32 {
      %cond = arith.cmpi slt, %i, %c4 : i32
      // CHECK: ttpg.warp_group_dot_scaled {{.*}} {isAsync = true}
      // CHECK-NEXT: ttpg.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
      %dot = ttpg.warp_group_dot_scaled %a scale %a_scale, %b scale %b_scale, %init, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x32xf8E4M3FN, #shared_f8, #smem> * !ttg.memdesc<32x64xf8E4M3FN, #shared_f8, #smem> -> tensor<64x64xf32, #mma_scaled>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
      scf.if %cond {
        %consumer = arith.addf %dot, %one : tensor<64x64xf32, #mma_scaled>
        tt.store %ptrs, %consumer : tensor<64x64x!tt.ptr<f32>, #mma_scaled>
        scf.yield
      }
      scf.yield
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#nvmma_128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensormap_predication
  tt.func public @tensormap_predication(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i32
    %c64 = arith.constant 64 : i32
    // CHECK: scf.if
    // CHECK: ttpg.tensormap_create
    // CHECK: ttpg.tensormap_fenceproxy_acquire
    // CHECK: scf.for
    // CHECK: scf.if
    // CHECK: ttpg.tensormap_create
    // CHECK: ttpg.tensormap_fenceproxy_acquire
    scf.for %i = %c0 to %arg3 step %arg2 : i32 {
      %desc = tt.make_tensor_descriptor %arg0, [%c128, %c64], [%c1_i64, %c1_i64] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : <f16>, <128x64xf16, #nvmma_128>
      %load = tt.descriptor_load %desc[%i, %i] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xf16, #nvmma_128> -> tensor<128x64xf16, #blocked>
      %add = arith.addf %load, %load {loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64xf16, #blocked>
    } {tt.num_stages = 3 : i32, tt.scheduled_max_stage = 1 : i32}
    tt.return
  }
}
