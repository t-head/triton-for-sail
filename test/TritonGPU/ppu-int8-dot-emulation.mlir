// RUN: triton-opt %s -split-input-file -tritonppugpu-accelerate-matmul | FileCheck %s

// int8 dots with per-K-tile bound < 2^24 are emulated via fp16 WGMMA with an
// exact int32 flush; larger tiles keep the scalar-FMA fallback.
// (ui8 is not testable: the tt.dot verifier rejects ui8 operands.)

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @int8_dot_emulated_via_fp16
  // K-tile bound 2^21 < 2^24: emulate; the fp16 dot is WGMMA-accelerated and
  // the tile sum flushes to int32 before joining the original accumulator.
  // CHECK-DAG: arith.constant dense<0.000000e+00> : tensor<64x16xf32
  // CHECK-DAG: arith.sitofp {{.*}} : tensor<64x128xi8, {{.*}}> to tensor<64x128xf16
  // CHECK-DAG: arith.sitofp {{.*}} : tensor<128x16xi8, {{.*}}> to tensor<128x16xf16
  // CHECK: ttpg.warp_group_dot {{.*}} : tensor<64x128xf16, {{.*}}> * !ttg.memdesc<128x16xf16
  // CHECK: arith.fptosi {{.*}} : tensor<64x16xf32, {{.*}}> to tensor<64x16xi32
  // CHECK: arith.addi {{.*}} : tensor<64x16xi32
  tt.func @int8_dot_emulated_via_fp16(%a: tensor<64x128xi8, #dot_a>, %b: tensor<128x16xi8, #dot_b>, %c: tensor<64x16xi32, #blocked>) -> tensor<64x16xi32, #blocked> {
    %0 = tt.dot %a, %b, %c : tensor<64x128xi8, #dot_a> * tensor<128x16xi8, #dot_b> -> tensor<64x16xi32, #blocked>
    tt.return %0 : tensor<64x16xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @int8_dot_large_k_tile_not_emulated
  // K-tile bound 2^24 is not < 2^24: no emulation; the dot keeps the
  // extsi-to-i32 scalar-FMA fallback.
  // CHECK-NOT: arith.sitofp
  // CHECK: arith.extsi {{.*}} : tensor<64x1024xi8
  // CHECK: arith.extsi {{.*}} : tensor<1024x16xi8
  // CHECK: tt.dot {{.*}} : tensor<64x1024xi32, {{.*}}> * tensor<1024x16xi32, {{.*}}> -> tensor<64x16xi32
  // CHECK-NOT: arith.fptosi
  // CHECK-NOT: ttpg.warp_group_dot
  tt.func @int8_dot_large_k_tile_not_emulated(%a: tensor<64x1024xi8, #dot_a>, %b: tensor<1024x16xi8, #dot_b>, %c: tensor<64x16xi32, #blocked>) -> tensor<64x16xi32, #blocked> {
    %0 = tt.dot %a, %b, %c : tensor<64x1024xi8, #dot_a> * tensor<1024x16xi8, #dot_b> -> tensor<64x16xi32, #blocked>
    tt.return %0 : tensor<64x16xi32, #blocked>
  }
}
