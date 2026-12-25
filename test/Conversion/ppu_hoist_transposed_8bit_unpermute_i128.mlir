// RUN: triton-opt %s -split-input-file -triton-ppu-hoist-transposed-8bit-unpermute | FileCheck %s

#mma1 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Regression: wide i128 scf.for bounds [2^64, 2^64 + 1) have static trip
  // count 1 (unprofitable) and must not abort getStaticTripCount().
  //
  // CHECK-LABEL: tt.func public @i128_wide_bounds_single_trip_unprofitable
  // CHECK: scf.for
  // CHECK-NOT: ppu.permuted_nonk
  // CHECK-NOT: ttpg.unpermute_mma_rows
  tt.func public @i128_wide_bounds_single_trip_unprofitable(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>) {
    %lb = arith.constant 18446744073709551616 : i128
    %ub = arith.constant 18446744073709551617 : i128
    %step = arith.constant 1 : i128
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %lb to %ub step %step iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i128 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Regression: i128 scf.for with trip count > INT64_MAX ([0, 2^100)) clamps
  // cleanly without aborting and hoists the profitable unpermute.
  //
  // CHECK-LABEL: tt.func public @i128_huge_trip_count_hoists
  // CHECK: scf.for
  // CHECK: ttg.local_load {{.*}} {ppu.permuted_nonk}
  // CHECK: ttpg.unpermute_mma_rows
  tt.func public @i128_huge_trip_count_hoists(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>) {
    %lb = arith.constant 0 : i128
    %ub = arith.constant 1267650600228229401496703205376 : i128
    %step = arith.constant 1 : i128
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma1>
    %res = scf.for %iv = %lb to %ub step %step iter_args(%acc = %zero) -> (tensor<64x16xf32, #mma1>) : i128 {
      %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x32xf8E4M3FN, #dot_a>
      %d = ttpg.warp_group_dot %a_reg, %b, %acc {inputPrecision = 0 : i32, isAsync = false, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x32xf8E4M3FN, #dot_a> * !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable> -> tensor<64x16xf32, #mma1>
      scf.yield %d : tensor<64x16xf32, #mma1>
    }
    tt.store %out, %res : tensor<64x16x!tt.ptr<f32>, #mma1>
    tt.return
  }

  // Regression: a public function called via tt.call may receive a
  // lane-varying scalar from its caller and must not be treated as a kernel.
  //
  // CHECK-LABEL: tt.func public @no_hoist_called_public_func
  // CHECK-NOT: ppu.permuted_nonk
  // CHECK-NOT: ttpg.unpermute_mma_rows
  tt.func public @no_hoist_called_public_func(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32, %cond: i1) {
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

  tt.func public @caller_of_public_func(
      %b: !ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma1>,
      %n: i32) {
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r", packed_element = 1 : i32, pure = true} -> i32
    %c16 = arith.constant 16 : i32
    %cond = arith.cmpi slt, %lane, %c16 : i32
    tt.call @no_hoist_called_public_func(%b, %out, %n, %cond) : (!ttg.memdesc<32x16xf8E4M3FN, #shared_b, #smem, mutable>, tensor<64x16x!tt.ptr<f32>, #mma1>, i32, i1) -> ()
    tt.return
  }
}
