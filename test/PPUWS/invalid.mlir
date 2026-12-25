// RUN: triton-opt %s -split-input-file -verify-diagnostics

tt.func @warp_group_missing_yield() -> f32 {
  // expected-error@+1 {{When ppuws.warp_group op has results, the first region should be terminated by ppuws.warp_group.yield op}}
  %0 = ppuws.warp_group
  partition0 num_warps(4) {
    ppuws.warp_group.return
  } -> f32
  tt.return %0 : f32
}
