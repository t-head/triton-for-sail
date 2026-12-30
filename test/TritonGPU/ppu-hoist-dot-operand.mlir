// RUN: triton-opt %s -tritongpu-remove-layout-conversions | FileCheck %s

// Step-5 decode #307: hoist the K conversion before transpose and reshape.
#load = #ttg.blocked<{sizePerThread = [1, 1, 16], threadsPerWarp = [16, 2, 1], warpsPerCTA = [1, 2, 1], order = [2, 0, 1]}>
#trans = #ttg.blocked<{sizePerThread = [1, 16, 1], threadsPerWarp = [16, 1, 2], warpsPerCTA = [1, 1, 2], order = [1, 0, 2]}>
#flat = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 2], order = [0, 1]}>
#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [1, 2], instrShape = [16, 16], vecSize = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

// The warp covers all 16 elements of dim 2. The first register dimension
// is now dim 0, so the generic shared buffer uses order [0, 1, 2].
#load_scalar = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 2, 1], order = [2, 0, 1]}>
#trans_scalar = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 16, 2], warpsPerCTA = [1, 1, 2], order = [1, 0, 2]}>
#flat_scalar = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @step5_307_packed_fp8_b
  // CHECK: %[[RAW:.*]] = tt.load
  // CHECK-NEXT: %[[CVT:.*]] = ttg.convert_layout %[[RAW]] {{.*}} -> tensor<16x32x16xi8, #linear
  // CHECK-NEXT: tt.trans %[[CVT]]
  // CHECK: tt.reshape {{.*}} -> tensor<256x32xi8, #ttg.dot_op<{opIdx = 1
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.dot
  tt.func public @step5_307_packed_fp8_b(%lhs: tensor<16x256xf8E4M3FN, #a>, %ptr: tensor<16x32x16x!tt.ptr<i8>, #load>) -> tensor<16x32xf32, #mma> {
    %zero = arith.constant dense<0.0> : tensor<16x32xf32, #mma>
    %raw = tt.load %ptr : tensor<16x32x16x!tt.ptr<i8>, #load>
    %t = tt.trans %raw {order = array<i32: 0, 2, 1>} : tensor<16x32x16xi8, #load> -> tensor<16x16x32xi8, #trans>
    %k = tt.reshape %t : tensor<16x16x32xi8, #trans> -> tensor<256x32xi8, #flat>
    %fp8 = tt.bitcast %k : tensor<256x32xi8, #flat> -> tensor<256x32xf8E4M3FN, #flat>
    %b = ttg.convert_layout %fp8 : tensor<256x32xf8E4M3FN, #flat> -> tensor<256x32xf8E4M3FN, #b>
    %out = tt.dot %lhs, %b, %zero : tensor<16x256xf8E4M3FN, #a> * tensor<256x32xf8E4M3FN, #b> -> tensor<16x32xf32, #mma>
    tt.return %out : tensor<16x32xf32, #mma>
  }

  // The inferred FP8 tile packs four elements per lane. At the i16 load
  // this spans two words, so a contiguous matrix load cannot use it.
  // CHECK-LABEL: @incompatible_linear
  // CHECK: %[[RAW:.*]] = tt.load
  // CHECK-NEXT: tt.trans %[[RAW]]
  // CHECK: %[[FP8:.*]] = tt.bitcast
  // CHECK-NEXT: %[[B:.*]] = ttg.convert_layout %[[FP8]] {{.*}} -> tensor<256x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1
  // CHECK: tt.dot {{.*}}, %[[B]],
  tt.func public @incompatible_linear(%lhs: tensor<16x256xf8E4M3FN, #a>, %ptr: tensor<16x32x16x!tt.ptr<i16>, #load>) -> tensor<16x32xf32, #mma> {
    %zero = arith.constant dense<0.0> : tensor<16x32xf32, #mma>
    %raw = tt.load %ptr : tensor<16x32x16x!tt.ptr<i16>, #load>
    %t = tt.trans %raw {order = array<i32: 0, 2, 1>} : tensor<16x32x16xi16, #load> -> tensor<16x16x32xi16, #trans>
    %k = tt.reshape %t : tensor<16x16x32xi16, #trans> -> tensor<256x32xi16, #flat>
    %bits = arith.trunci %k : tensor<256x32xi16, #flat> to tensor<256x32xi8, #flat>
    %fp8 = tt.bitcast %bits : tensor<256x32xi8, #flat> -> tensor<256x32xf8E4M3FN, #flat>
    %b = ttg.convert_layout %fp8 : tensor<256x32xf8E4M3FN, #flat> -> tensor<256x32xf8E4M3FN, #b>
    %out = tt.dot %lhs, %b, %zero : tensor<16x256xf8E4M3FN, #a> * tensor<256x32xf8E4M3FN, #b> -> tensor<16x32xf32, #mma>
    tt.return %out : tensor<16x32xf32, #mma>
  }

  // The store keeps the original K path alive. The generic buffer still
  // supports a contiguous matrix load for the rematerialized dot path.
  // CHECK-LABEL: @generic_compatible
  // CHECK: scf.for
  // CHECK: %[[RAW:.*]] = tt.load
  // CHECK-NEXT: %[[CVT:.*]] = ttg.convert_layout %[[RAW]] {{.*}} -> tensor<16x32x16xi8, #linear
  // CHECK-DAG: %[[DOT_T:.*]] = tt.trans %[[CVT]]
  // CHECK-DAG: %[[STORE_T:.*]] = tt.trans %[[RAW]]
  // CHECK-DAG: %[[DOT_K:.*]] = tt.reshape %[[DOT_T]] {{.*}} -> tensor<256x32xi8, #ttg.dot_op<{opIdx = 1
  // CHECK-DAG: %[[STORE_K:.*]] = tt.reshape %[[STORE_T]]
  // CHECK: tt.store {{.*}}, %[[STORE_K]]
  // CHECK: %[[B:.*]] = tt.bitcast %[[DOT_K]]
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.dot {{.*}}, %[[B]],
  tt.func public @generic_compatible(%n: index, %dst: tensor<256x32x!tt.ptr<i8>, #flat>, %lhs: tensor<16x256xf8E4M3FN, #a>, %ptr: tensor<16x32x16x!tt.ptr<i8>, #load>) -> tensor<16x32xf32, #mma> {
    %zero = arith.constant dense<0.0> : tensor<16x32xf32, #mma>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<16x32xf32, #mma>) {
      %raw = tt.load %ptr : tensor<16x32x16x!tt.ptr<i8>, #load>
      %t = tt.trans %raw {order = array<i32: 0, 2, 1>} : tensor<16x32x16xi8, #load> -> tensor<16x16x32xi8, #trans>
      %k = tt.reshape %t : tensor<16x16x32xi8, #trans> -> tensor<256x32xi8, #flat>
      tt.store %dst, %k : tensor<256x32x!tt.ptr<i8>, #flat>
      %fp8 = tt.bitcast %k : tensor<256x32xi8, #flat> -> tensor<256x32xf8E4M3FN, #flat>
      %b = ttg.convert_layout %fp8 : tensor<256x32xf8E4M3FN, #flat> -> tensor<256x32xf8E4M3FN, #b>
      %out = tt.dot %lhs, %b, %acc : tensor<16x256xf8E4M3FN, #a> * tensor<256x32xf8E4M3FN, #b> -> tensor<16x32xf32, #mma>
      scf.yield %out : tensor<16x32xf32, #mma>
    }
    tt.return %result : tensor<16x32xf32, #mma>
  }

  // Same outside user, but the generic buffer is contiguous in dim 0
  // while the inferred matrix load needs dim 2. Keep the conversion at dot.
  // CHECK-LABEL: @generic_incompatible
  // CHECK: scf.for
  // CHECK: %[[RAW:.*]] = tt.load
  // CHECK-NEXT: %[[T:.*]] = tt.trans %[[RAW]]
  // CHECK-NEXT: %[[K:.*]] = tt.reshape %[[T]]
  // CHECK: tt.store {{.*}}, %[[K]]
  // CHECK: %[[FP8:.*]] = tt.bitcast %[[K]]
  // CHECK-NEXT: %[[B:.*]] = ttg.convert_layout %[[FP8]] {{.*}} -> tensor<256x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1
  // CHECK: tt.dot {{.*}}, %[[B]],
  tt.func public @generic_incompatible(%n: index, %dst: tensor<256x32x!tt.ptr<i8>, #flat_scalar>, %lhs: tensor<16x256xf8E4M3FN, #a>, %ptr: tensor<16x32x16x!tt.ptr<i8>, #load_scalar>) -> tensor<16x32xf32, #mma> {
    %zero = arith.constant dense<0.0> : tensor<16x32xf32, #mma>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<16x32xf32, #mma>) {
      %raw = tt.load %ptr : tensor<16x32x16x!tt.ptr<i8>, #load_scalar>
      %t = tt.trans %raw {order = array<i32: 0, 2, 1>} : tensor<16x32x16xi8, #load_scalar> -> tensor<16x16x32xi8, #trans_scalar>
      %k = tt.reshape %t : tensor<16x16x32xi8, #trans_scalar> -> tensor<256x32xi8, #flat_scalar>
      tt.store %dst, %k : tensor<256x32x!tt.ptr<i8>, #flat_scalar>
      %fp8 = tt.bitcast %k : tensor<256x32xi8, #flat_scalar> -> tensor<256x32xf8E4M3FN, #flat_scalar>
      %b = ttg.convert_layout %fp8 : tensor<256x32xf8E4M3FN, #flat_scalar> -> tensor<256x32xf8E4M3FN, #b>
      %out = tt.dot %lhs, %b, %acc : tensor<16x256xf8E4M3FN, #a> * tensor<256x32xf8E4M3FN, #b> -> tensor<16x32xf32, #mma>
      scf.yield %out : tensor<16x32xf32, #mma>
    }
    tt.return %result : tensor<16x32xf32, #mma>
  }
}
