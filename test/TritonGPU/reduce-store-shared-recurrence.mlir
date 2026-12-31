// RUN: triton-opt %s -tritongpu-remove-layout-conversions -cse | FileCheck %s
// Both stores should share a single slice recurrence alongside the original.
// CHECK-LABEL: @two_stores
// CHECK: %[[LOOP:[a-zA-Z0-9_]+]]:2 = scf.for
// CHECK-SAME: iter_args(%[[ORIG:[^ ]+]] = {{[^,]+}}, %[[SHADOW:[^ ]+]] =
// CHECK: tt.store %[[SHADOW]],
// CHECK: %[[SECOND:[^ ]+]] = tt.addptr %[[SHADOW]],
// CHECK: tt.store %[[SECOND]],
// CHECK: %[[NEXT:[^ ]+]] = tt.addptr %[[SHADOW]],
// CHECK: scf.yield %{{[^,]+}}, %[[NEXT]]
// CHECK: tt.store %[[LOOP]]#0,
#reduction = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 2], order = [0, 1]}>
#reduced = #ttg.slice<{dim = 1, parent = #reduction}>
#output = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>

module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @two_stores(%input: tensor<128x8xf32, #reduction>, %dst: !tt.ptr<f32>, %other: tensor<128xf32, #output>, %end: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %reduced = "tt.reduce"(%input) <{axis = 1 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) : (tensor<128x8xf32, #reduction>) -> tensor<128xf32, #reduced>
    %value = ttg.convert_layout %reduced : tensor<128xf32, #reduced> -> tensor<128xf32, #output>
    %init = tt.splat %dst : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #output>
    %offset = arith.constant dense<256> : tensor<128xi32, #output>
    %last = scf.for %i = %c0 to %end step %c1 iter_args(%ptr = %init) -> (tensor<128x!tt.ptr<f32>, #output>) : i32 {
      tt.store %ptr, %value : tensor<128x!tt.ptr<f32>, #output>
      %ones = arith.constant dense<1.0> : tensor<128xf32, #reduced>
      %inc = arith.addf %reduced, %ones : tensor<128xf32, #reduced>
      %v2 = ttg.convert_layout %inc : tensor<128xf32, #reduced> -> tensor<128xf32, #output>
      %off = arith.constant dense<128> : tensor<128xi32, #output>
      %p2 = tt.addptr %ptr, %off : tensor<128x!tt.ptr<f32>, #output>, tensor<128xi32, #output>
      tt.store %p2, %v2 : tensor<128x!tt.ptr<f32>, #output>
      %next = tt.addptr %ptr, %offset : tensor<128x!tt.ptr<f32>, #output>, tensor<128xi32, #output>
      scf.yield %next : tensor<128x!tt.ptr<f32>, #output>
    }
    tt.store %last, %other : tensor<128x!tt.ptr<f32>, #output>
    tt.return
  }
}
