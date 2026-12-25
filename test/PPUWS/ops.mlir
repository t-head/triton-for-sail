// RUN: triton-opt %s -split-input-file | triton-opt -split-input-file | FileCheck %s

// CHECK-LABEL: @warp_group_multiple_results
tt.func @warp_group_multiple_results() -> (i32, f32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1.0 : f32
  // CHECK: %[[RESULTS:.*]]:2 = ppuws.warp_group
  %0:2 = ppuws.warp_group
  partition0 num_warps(4) {
    // CHECK: ppuws.warp_group.yield {{.*}} : i32, f32
    ppuws.warp_group.yield %c0, %c1 : i32, f32
  }
  partition1 num_warps(4) {
    ppuws.warp_group.return
  } -> (i32, f32)
  // CHECK: } -> (i32, f32)
  // CHECK: tt.return %[[RESULTS]]#0, %[[RESULTS]]#1 : i32, f32
  tt.return %0#0, %0#1 : i32, f32
}

// -----

// CHECK-LABEL: @warp_group_explicit_result
tt.func @warp_group_explicit_result() -> i32 {
  %c0 = arith.constant 0 : i32
  // CHECK: %[[RESULT:.*]] = ppuws.warp_group
  %0 = ppuws.warp_group
  partition0 num_warps(4) {
    ppuws.warp_group.yield %c0 : i32
  } -> i32
  // CHECK: } -> i32
  // CHECK: tt.return %[[RESULT]] : i32
  tt.return %0 : i32
}

// -----

// CHECK-LABEL: @warp_group_no_results
tt.func @warp_group_no_results() {
  // CHECK: ppuws.warp_group
  ppuws.warp_group
  partition0 num_warps(4) {
    // CHECK: ppuws.warp_group.return
    ppuws.warp_group.return
  }
  tt.return
}
