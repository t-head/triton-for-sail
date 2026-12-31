// RUN: triton-opt %s -triton-ppu-gpu-plan-cta --split-input-file | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
// CHECK: #blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = {{\[\[1\], \[2\]\]}}}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @ppu_reduce_1d_split_ctas
  // CHECK: "tt.reduce"(%{{.*}}) <{axis = 0 : i32}>
  // CHECK: tt.reduce.return %{{.*}} : f32
  // CHECK-NEXT: }) : (tensor<65536xf32, #blocked>) -> f32
  tt.func @ppu_reduce_1d_split_ctas() -> f32 {
    %cst = arith.constant dense<0.000000e+00> : tensor<65536xf32, #blocked>
    %red = "tt.reduce"(%cst) <{axis = 0 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) : (tensor<65536xf32, #blocked>) -> f32
    tt.return %red : f32
  }
}

// -----

#blocked_a = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0]]}>
#blocked_s = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0]]}>
#blocked_d = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @ppu_dot_scaled_trans_multi_cta
  // CHECK: tt.trans
  // CHECK: tt.dot_scaled
  // CHECK-SAME: tensor<256x128xf32,
  tt.func @ppu_dot_scaled_trans_multi_cta(%out: !tt.ptr<f32>) {
    %a = arith.constant dense<0.0> : tensor<256x128xf8E4M3FN, #blocked_a>
    %sa = arith.constant dense<127> : tensor<256x4xi8, #blocked_s>
    %bt = arith.constant dense<0.0> : tensor<128x128xf8E4M3FN, #blocked_a>
    %sb = arith.constant dense<127> : tensor<128x4xi8, #blocked_s>
    %b = tt.trans %bt {order = array<i32: 1, 0>} : tensor<128x128xf8E4M3FN, #blocked_a> -> tensor<128x128xf8E4M3FN, #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 0]]}>>
    %c = arith.constant dense<0.0> : tensor<256x128xf32, #blocked_d>
    %d = tt.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x128xf8E4M3FN, #blocked_a>, tensor<256x4xi8, #blocked_s> * tensor<128x128xf8E4M3FN, #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 0]]}>>, tensor<128x4xi8, #blocked_s> -> tensor<256x128xf32, #blocked_d>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<256x128x!tt.ptr<f32>, #blocked_d>
    tt.store %ptrs, %d : tensor<256x128x!tt.ptr<f32>, #blocked_d>
    tt.return
  }
}
