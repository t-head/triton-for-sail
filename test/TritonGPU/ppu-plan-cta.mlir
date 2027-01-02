// RUN: triton-opt %s -split-input-file -triton-ppu-gpu-assign-cga-layouts | FileCheck %s
// RUN: triton-opt %s -split-input-file -triton-ppu-gpu-optimize-cta-locality | FileCheck %s --check-prefix=LOCALITY

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
// CHECK: #[[$REDUCE_LAYOUT:.*]] = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = {{\[\[1\], \[2\]\]}}}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @ppu_reduce_1d_split_ctas
  // CHECK: "tt.reduce"(%{{.*}}) <{axis = 0 : i32}>
  // CHECK: tt.reduce.return %{{.*}} : f32
  // CHECK-NEXT: }) : (tensor<65536xf32, #[[$REDUCE_LAYOUT]]>) -> f32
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

#orig = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1], [0, 2]]}>
#planned = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1], [1, 0]]}>
#offsets = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
#offsets_split = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1], [2]]}>

// LOCALITY-DAG: #[[$SCATTER_ORIG:.*]] = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = {{\[\[0, 1\], \[0, 2\]\]}}}>
// LOCALITY-DAG: #[[$SCATTER_TARGET:.*]] = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = {{\[\[0, 1\], \[1, 0\]\]}}}>
// LOCALITY-DAG: #[[$SCATTER_CONVERTED:.*]] = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = {{\[\[0, 1\], \[1, 0\]\]}}}>
// LOCALITY-DAG: #[[$SCATTER_OFFSETS:.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = {{\[\[0\], \[0\]\]}}}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // LOCALITY-LABEL: tt.func @descriptor_scatter_keeps_offsets_layout
  // LOCALITY: %[[OFFSETS:.*]] = tt.make_range {{.*}} : tensor<128xi32, #[[$SCATTER_OFFSETS]]>
  // LOCALITY: %[[DATA:.*]] = ttg.convert_layout %arg2 : tensor<128x128xf32, #[[$SCATTER_TARGET]]> -> tensor<128x128xf32, #[[$SCATTER_CONVERTED]]>
  // LOCALITY: tt.descriptor_scatter %arg0[%[[OFFSETS]], %arg1], %[[DATA]] : !tt.tensordesc<1x128xf32>, tensor<128xi32, #[[$SCATTER_OFFSETS]]>, i32, tensor<128x128xf32, #[[$SCATTER_CONVERTED]]>
  tt.func @descriptor_scatter_keeps_offsets_layout(%desc: !tt.tensordesc<1x128xf32>, %y: i32, %src: tensor<128x128xf32, #planned>) {
    %x = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #offsets>
    %converted = ttg.convert_layout %src : tensor<128x128xf32, #planned> -> tensor<128x128xf32, #orig>
    tt.descriptor_scatter %desc[%x, %y], %converted : !tt.tensordesc<1x128xf32>, tensor<128xi32, #offsets>, i32, tensor<128x128xf32, #orig>
    tt.return
  }

  // LOCALITY-LABEL: tt.func @descriptor_scatter_does_not_propagate_offsets_layout
  // LOCALITY: %[[OFFSETS:.*]] = tt.make_range
  // LOCALITY: %[[CONVERT:.*]] = ttg.convert_layout %[[OFFSETS]] : tensor<128xi32, {{.*}}> -> tensor<128xi32, #[[$SCATTER_OFFSETS]]>
  // LOCALITY: %[[DATA:.*]] = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #[[$SCATTER_ORIG]]>
  // LOCALITY: tt.descriptor_scatter %arg0[%[[CONVERT]], %arg1], %[[DATA]] : !tt.tensordesc<1x128xf32>, tensor<128xi32, #[[$SCATTER_OFFSETS]]>, i32, tensor<128x128xf32, #[[$SCATTER_ORIG]]>
  tt.func @descriptor_scatter_does_not_propagate_offsets_layout(%desc: !tt.tensordesc<1x128xf32>, %y: i32) {
    %x = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #offsets_split>
    %converted = ttg.convert_layout %x : tensor<128xi32, #offsets_split> -> tensor<128xi32, #offsets>
    %data = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #orig>
    tt.descriptor_scatter %desc[%converted, %y], %data : !tt.tensordesc<1x128xf32>, tensor<128xi32, #offsets>, i32, tensor<128x128xf32, #orig>
    tt.return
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
    %d = tt.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e4m3 rhs = e4m3 {fastMath = true} : tensor<256x128xf8E4M3FN, #blocked_a>, tensor<256x4xi8, #blocked_s> * tensor<128x128xf8E4M3FN, #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 0]]}>>, tensor<128x4xi8, #blocked_s> -> tensor<256x128xf32, #blocked_d>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<256x128x!tt.ptr<f32>, #blocked_d>
    tt.store %ptrs, %d : tensor<256x128x!tt.ptr<f32>, #blocked_d>
    tt.return
  }
}

// -----

// M=128 leaves both CTAs on N. Only the RHS scale must split on dim 0,
// including when the same SSA value is supplied for both scales.
#data = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0]]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0]]}>
// CHECK-DAG: #[[$BS:.*]] = #ttg.blocked<{sizePerThread = [1, 1], {{.*}}CGALayout = {{\[\[1, 0\]\]}}}>
// CHECK-DAG: #[[$NSPLIT:.*]] = #ttg.blocked<{sizePerThread = [1, 4], {{.*}}CGALayout = {{\[\[0, 1\]\]}}}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @dot_scaled_n_split
  // CHECK: %[[SB:.*]] = ttg.convert_layout %arg3 : {{.*}} -> tensor<128x4xi8, #[[$BS]]>
  // CHECK: tt.dot_scaled %arg0 scale %arg2, %{{.*}} scale %[[SB]],
  // CHECK-SAME: -> tensor<128x128xf32, #[[$NSPLIT]]>
  // CHECK: %[[SHARED:.*]] = ttg.convert_layout %arg2 : {{.*}} -> tensor<128x4xi8, #[[$BS]]>
  // CHECK: tt.dot_scaled %arg0 scale %arg2, %{{.*}} scale %[[SHARED]],
  tt.func @dot_scaled_n_split(%a: tensor<128x128xf8E4M3FN, #data>, %b: tensor<128x128xf8E4M3FN, #data>, %sa: tensor<128x4xi8, #scale>, %sb: tensor<128x4xi8, #scale>) -> tensor<128x128xf32, #data> {
    %c = arith.constant dense<0.0> : tensor<128x128xf32, #data>
    %d = tt.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e4m3 rhs = e4m3 {fastMath = true} : tensor<128x128xf8E4M3FN, #data>, tensor<128x4xi8, #scale> * tensor<128x128xf8E4M3FN, #data>, tensor<128x4xi8, #scale> -> tensor<128x128xf32, #data>
    %e = tt.dot_scaled %a scale %sa, %b scale %sa, %d lhs = e4m3 rhs = e4m3 {fastMath = true} : tensor<128x128xf8E4M3FN, #data>, tensor<128x4xi8, #scale> * tensor<128x128xf8E4M3FN, #data>, tensor<128x4xi8, #scale> -> tensor<128x128xf32, #data>
    tt.return %e : tensor<128x128xf32, #data>
  }
}
