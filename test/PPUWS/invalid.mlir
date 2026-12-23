// RUN: triton-opt %s -split-input-file -verify-diagnostics

tt.func @warp_group_result_type_mismatch() -> i32 {
  %c0 = arith.constant 0.0 : f32
  // expected-error@+1 {{Mismatch in the types of results returned by ppuws.warp_group op}}
  %0 = ppuws.warp_group
  partition0 num_warps(4) {
    ppuws.warp_group.yield %c0 : f32
  } -> i32
  tt.return %0 : i32
}
