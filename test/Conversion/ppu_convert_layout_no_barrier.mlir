// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions -cse | FileCheck %s --check-prefix=TTGIR
// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions -cse -convert-scf-to-cf -allocate-shared-memory-ppu=compute-capability=90 -convert-triton-gpu-to-llvm-ppu=compute-capability=90 | FileCheck %s --check-prefix=LLVM

// Test 1 (Positive): Online-softmax style 2D running sum loop where a
// warp-distributed slice/linear tensor (`4x16`, warp=[[1,0],[2,0]]) combines
// with a broadcast-expanded warp-replicated MMA layout (`4x16`, warp=[[0,0],[0,0]]).
// RemoveLayoutConversions should keep the loop-carried accumulator in the
// warp-distributed slice layout and hoist the conversion above `tt.broadcast`
// to `1x16` (register-only), yielding 0 shared memory and 0 CTA barriers.

#linear = #ttg.linear<{register = [[0, 0, 1], [0, 8, 0], [0, 0, 8]], lane = [[0, 0, 2], [0, 0, 4], [0, 1, 0], [0, 2, 0], [0, 4, 0]], warp = [[1, 0, 0], [2, 0, 0]], block = []}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>

// LLVM: module attributes {{{.*}}ttg.shared = 0 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // TTGIR-LABEL: tt.func public @softmax_l_i_2d_loop_no_barrier
  // TTGIR: scf.for {{.*}} -> {{.*}}tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  // TTGIR: ttg.convert_layout {{.*}} : tensor<1x16xf32, #mma> -> tensor<1x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  // TTGIR: tt.broadcast {{.*}} : tensor<1x16xf32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  // TTGIR-NOT: ttg.convert_layout {{.*}} : tensor<4x16xf32,
  // TTGIR: arith.addf {{.*}} : tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  //
  // LLVM-LABEL: llvm.func @softmax_l_i_2d_loop_no_barrier
  // LLVM-NOT: nvvm.barrier0
  // LLVM: llvm.return
  tt.func public @softmax_l_i_2d_loop_no_barrier(
      %p_T: tensor<64x16xf32, #mma>,
      %alpha: tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma}>>,
      %out: tensor<4x16x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #linear}>>,
      %c0: i32, %c4: i32, %c1: i32) {
    %l_init = arith.constant dense<0.000000e+00> : tensor<4x16xf32, #mma>
    %res = scf.for %iv = %c0 to %c4 step %c1 iter_args(%l_i_2d = %l_init) -> (tensor<4x16xf32, #mma>) : i32 {
      %a_exp = tt.expand_dims %alpha {axis = 0 : i32} : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x16xf32, #mma>
      %a_bcast = tt.broadcast %a_exp : tensor<1x16xf32, #mma> -> tensor<4x16xf32, #mma>
      %l_scaled = arith.mulf %l_i_2d, %a_bcast : tensor<4x16xf32, #mma>
      %p_3d = tt.reshape %p_T : tensor<64x16xf32, #mma> -> tensor<4x16x16xf32, #linear>
      %l_blk = "tt.reduce"(%p_3d) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %r = arith.addf %a, %b : f32
        tt.reduce.return %r : f32
      }) : (tensor<4x16x16xf32, #linear>) -> tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
      %l_blk_mma = ttg.convert_layout %l_blk : tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<4x16xf32, #mma>
      %l_next = arith.addf %l_scaled, %l_blk_mma : tensor<4x16xf32, #mma>
      scf.yield %l_next : tensor<4x16xf32, #mma>
    }
    %res_slice = ttg.convert_layout %res : tensor<4x16xf32, #mma> -> tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
    tt.store %out, %res_slice : tensor<4x16x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #linear}>>
    tt.return
  }
}

// -----

// Test 2 (Positive): Epilogue reduction downstream of the loop-carried
// warp-distributed accumulator keeps the reduction input in `#slice1` directly
// (no pre-reduce cross-warp `convert_layout` into `#mma`), and any final
// conversion from `slice<0, slice<1, #linear>>` to `slice<0, #mma>` is a
// zero-cost identity in LLVM lowering.

#linear = #ttg.linear<{register = [[0, 0, 1], [0, 8, 0], [0, 0, 8]], lane = [[0, 0, 2], [0, 0, 4], [0, 1, 0], [0, 2, 0], [0, 4, 0]], warp = [[1, 0, 0], [2, 0, 0]], block = []}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // TTGIR-LABEL: tt.func public @softmax_l_i_2d_with_epilogue_reduce
  // TTGIR: %[[LOOP_RES:.*]] = scf.for {{.*}} -> {{.*}}tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  // TTGIR-NOT: ttg.convert_layout {{.*}} : tensor<4x16xf32,
  // TTGIR: scf.yield {{.*}} : tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  // TTGIR: "tt.reduce"(%[[LOOP_RES]]) <{axis = 0 : i32}>
  // TTGIR: (tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #linear}>}>>
  //
  // LLVM-LABEL: llvm.func @softmax_l_i_2d_with_epilogue_reduce
  // LLVM: llvm.return
  tt.func public @softmax_l_i_2d_with_epilogue_reduce(
      %p_T: tensor<64x16xf32, #mma>,
      %alpha: tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma}>>,
      %out: tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>,
      %c0: i32, %c4: i32, %c1: i32) {
    %l_init = arith.constant dense<0.000000e+00> : tensor<4x16xf32, #mma>
    %res = scf.for %iv = %c0 to %c4 step %c1 iter_args(%l_i_2d = %l_init) -> (tensor<4x16xf32, #mma>) : i32 {
      %a_exp = tt.expand_dims %alpha {axis = 0 : i32} : tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x16xf32, #mma>
      %a_bcast = tt.broadcast %a_exp : tensor<1x16xf32, #mma> -> tensor<4x16xf32, #mma>
      %l_scaled = arith.mulf %l_i_2d, %a_bcast : tensor<4x16xf32, #mma>
      %p_3d = tt.reshape %p_T : tensor<64x16xf32, #mma> -> tensor<4x16x16xf32, #linear>
      %l_blk = "tt.reduce"(%p_3d) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %r = arith.addf %a, %b : f32
        tt.reduce.return %r : f32
      }) : (tensor<4x16x16xf32, #linear>) -> tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>
      %l_blk_mma = ttg.convert_layout %l_blk : tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<4x16xf32, #mma>
      %l_next = arith.addf %l_scaled, %l_blk_mma : tensor<4x16xf32, #mma>
      scf.yield %l_next : tensor<4x16xf32, #mma>
    }
    %l_i = "tt.reduce"(%res) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<4x16xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #mma}>>
    tt.store %out, %l_i : tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #mma}>>
    tt.return
  }
}

// -----

// Test 3 (Negative): A genuinely cross-warp conversion from a non-replicated
// warp-distributed layout (`#slice1`) into a warp-replicated `#mma` layout
// required by a sink must still lower through shared memory and emit CTA
// `nvvm.barrier0`.

#linear = #ttg.linear<{register = [[0, 0, 1], [0, 8, 0], [0, 0, 8]], lane = [[0, 0, 2], [0, 0, 4], [0, 1, 0], [0, 2, 0], [0, 4, 0]], warp = [[1, 0, 0], [2, 0, 0]], block = []}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // TTGIR-LABEL: tt.func public @cross_warp_non_replicated_keeps_barrier
  // TTGIR: ttg.convert_layout {{.*}} : tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<4x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @cross_warp_non_replicated_keeps_barrier
  // LLVM: nvvm.barrier0
  // LLVM: llvm.return
  tt.func public @cross_warp_non_replicated_keeps_barrier(
      %src: tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>>,
      %out: tensor<4x16x!tt.ptr<f32>, #mma>) {
    %cvt = ttg.convert_layout %src : tensor<4x16xf32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<4x16xf32, #mma>
    tt.store %out, %cvt : tensor<4x16x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

// Test 4 (Regression guard): On a full MMA tile (`64x16`) where both `#mma`
// and `#blocked` have 0 free warp bits, conflict resolution still prefers `#mma`.

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // TTGIR-LABEL: tt.func public @full_tile_mma_preference_preserved
  // TTGIR: arith.addf {{.*}} : tensor<64x16xf32, #mma>
  //
  // LLVM-LABEL: llvm.func @full_tile_mma_preference_preserved
  // LLVM: llvm.return
  tt.func public @full_tile_mma_preference_preserved(
      %a: tensor<64x16xf32, #mma>,
      %b: tensor<64x16xf32, #blocked>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma>) {
    %b_mma = ttg.convert_layout %b : tensor<64x16xf32, #blocked> -> tensor<64x16xf32, #mma>
    %sum = arith.addf %a, %b_mma : tensor<64x16xf32, #mma>
    tt.store %out, %sum : tensor<64x16x!tt.ptr<f32>, #mma>
    tt.return
  }
}
