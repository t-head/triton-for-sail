// RUN: triton-opt %s -tritongpu-remove-layout-conversions | FileCheck %s

// The external store keeps the original recurrence alive. Adding a shadow
// pointer to this loop would leave the second result without a partition.
// CHECK-LABEL: tt.func public @partition_output
// CHECK: %[[LAST:[a-zA-Z0-9_]+]] = scf.for
// CHECK: tt.store
// CHECK: scf.yield
// CHECK: ttg.partition.outputs = [array<i32: 0>]
// CHECK: tt.store %[[LAST]],

#src = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 2], order = [0, 1]}>
#slice = #ttg.slice<{dim = 1, parent = #src}>
#dst = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @partition_output(%x: tensor<64x2xf32, #src>, %out: !tt.ptr<f32>, %other: tensor<64xf32, #dst>, %n: i32) {
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<64x2xf32, #src>) -> tensor<64xf32, #slice>
    %v = ttg.convert_layout %sum : tensor<64xf32, #slice> -> tensor<64xf32, #dst>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #dst>
    %stride = arith.constant dense<64> : tensor<64xi32, #dst>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %last = scf.for %i = %zero to %n step %one iter_args(%p = %ptr) -> (tensor<64x!tt.ptr<f32>, #dst>) : i32 {
      tt.store %p, %v {ttg.partition = array<i32: 0>} : tensor<64x!tt.ptr<f32>, #dst>
      %next = tt.addptr %p, %stride {ttg.partition = array<i32: 0>} : tensor<64x!tt.ptr<f32>, #dst>, tensor<64xi32, #dst>
      scf.yield {ttg.partition = array<i32: 0>} %next : tensor<64x!tt.ptr<f32>, #dst>
    } {ttg.partition.stages = [0], ttg.warp_specialize.tag = 0 : i32, ttg.partition = array<i32: 0>, ttg.partition.outputs = [array<i32: 0>]}
    tt.store %last, %other : tensor<64x!tt.ptr<f32>, #dst>
    tt.return
  }
}
