// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-triton-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-ppu --convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s

// 4-warp axis=0 reduction on a 64x16 MMA-like linear layout (e.g. Softmax row-max):
// Emits a single CTA barrier, vectorized 4-element SMEM loads, and register
// tree combines without a second CTA barrier or cross-warp shuffle round.
#linear_mma = #ttg.linear<{register = [[0, 1], [8, 0], [0, 8]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_4warp_linear_axis0
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi32>
  // CHECK: llvm.intr.maxnum
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_4warp_linear_axis0(%arg0: tensor<64x16xf32, #linear_mma>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #linear_mma}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maxnumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<64x16xf32, #linear_mma>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #linear_mma}>>
    tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #linear_mma}>>
  }
}

// -----

// 2-warp axis=1 reduction: single CTA barrier with vector<2xi32> loads.
#blocked_2w = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_2warp_axis1
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi32>
  // CHECK: llvm.fadd
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_2warp_axis1(%arg0: tensor<16x128xf32, #blocked_2w>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked_2w}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<16x128xf32, #blocked_2w>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked_2w}>>
    tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked_2w}>>
  }
}

// -----

// 8-warp 1D->scalar reduction: single CTA barrier with two 128-bit vector loads.
#blocked_8w = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_8warp_scalar_axis0
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi32>
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi32>
  // CHECK: llvm.intr.maxnum
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_8warp_scalar_axis0(%arg0: tensor<1024xf32, #blocked_8w>) -> f32 {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maxnumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<1024xf32, #blocked_8w>) -> f32
    tt.return %0 : f32
  }
}

// -----

// 4-warp multi-operand reduction (argmax): single CTA barrier combining both
// value and index operands in registers.
#blocked_4w = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_4warp_multi_operand_argmax
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi32>
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi32>
  // CHECK: llvm.fcmp
  // CHECK: llvm.select
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_4warp_multi_operand_argmax(%vals: tensor<64x16xf32, #blocked_4w>, %idxs: tensor<64x16xi32, #blocked_4w>) -> (tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_4w}>>, tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_4w}>>) {
    %0:2 = "tt.reduce"(%vals, %idxs) <{axis = 0 : i32}> ({
    ^bb0(%v0: f32, %i0: i32, %v1: f32, %i1: i32):
      %gt = arith.cmpf ogt, %v0, %v1 : f32
      %eq = arith.cmpf oeq, %v0, %v1 : f32
      %lt = arith.cmpi slt, %i0, %i1 : i32
      %tie = arith.andi %eq, %lt : i1
      %pick0 = arith.ori %gt, %tie : i1
      %rv = arith.select %pick0, %v0, %v1 : f32
      %ri = arith.select %pick0, %i0, %i1 : i32
      tt.reduce.return %rv, %ri : f32, i32
    }) : (tensor<64x16xf32, #blocked_4w>, tensor<64x16xi32, #blocked_4w>) -> (tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_4w}>>, tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_4w}>>)
    tt.return %0#0, %0#1 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_4w}>>, tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_4w}>>
  }
}

// -----

// Fallback test 1: 16 warps along reduction axis (> 8) falls back cleanly to
// the 2-barrier shuffle reduction path.
#blocked_16w = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [16, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_16warp_fallback_2bar
  // CHECK: nvvm.barrier0
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_16warp_fallback_2bar(%arg0: tensor<512x16xf32, #blocked_16w>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_16w}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maxnumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<512x16xf32, #blocked_16w>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_16w}>>
    tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_16w}>>
  }
}

// -----

// Fallback test 2: many unique output elements per thread (64 * 4 = 256 > 64)
// falls back cleanly to the 2-barrier shuffle reduction path.
#blocked_many = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_many_elems_fallback_2bar
  // CHECK: nvvm.barrier0
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_many_elems_fallback_2bar(%arg0: tensor<128x64xf32, #blocked_many>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_many}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maxnumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<128x64xf32, #blocked_many>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_many}>>
    tt.return %0 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_many}>>
  }
}

// -----

// Sub-byte i1 4-warp reduction: single CTA barrier using scalar i1 loads.
#blocked_i1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_4warp_i1_scalar_loads
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i1
  // CHECK: llvm.or
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: st.shared
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_4warp_i1_scalar_loads(%arg0: tensor<64x16xi1, #blocked_i1>) -> tensor<16xi1, #ttg.slice<{dim = 0, parent = #blocked_i1}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.ori %a, %b : i1
      tt.reduce.return %r : i1
    }) : (tensor<64x16xi1, #blocked_i1>) -> tensor<16xi1, #ttg.slice<{dim = 0, parent = #blocked_i1}>>
    tt.return %0 : tensor<16xi1, #ttg.slice<{dim = 0, parent = #blocked_i1}>>
  }
}

// -----

// Fallback test 3: non-speculatable/impure combiner (arith.divsi can trap)
// falls back cleanly to the 2-barrier shuffle reduction path.
#blocked_impure = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_impure_combiner_fallback_2bar
  // CHECK: nvvm.barrier0
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_impure_combiner_fallback_2bar(%arg0: tensor<64x16xi32, #blocked_impure>) -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_impure}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.divsi %a, %b : i32
      tt.reduce.return %r : i32
    }) : (tensor<64x16xi32, #blocked_impure>) -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_impure}>>
    tt.return %0 : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_impure}>>
  }
}

// -----

// Fallback test 4: combiner capturing an external runtime SSA value (which may
// be thread- or warp-dependent) falls back cleanly to the 2-barrier shuffle
// reduction path.
#blocked_capture = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_captured_value_fallback_2bar
  // CHECK: nvvm.barrier0
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_captured_value_fallback_2bar(%arg0: tensor<64x16xf32, #blocked_capture>, %bias: f32) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_capture}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      %r = arith.addf %s, %bias : f32
      tt.reduce.return %r : f32
    }) : (tensor<64x16xf32, #blocked_capture>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_capture}>>
    tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked_capture}>>
  }
}

// -----

// Fallback test 5: combiner containing a pure thread-dependent op
// (nvvm.read.ptx.sreg.tid.x) falls back cleanly to the 2-barrier shuffle
// reduction path instead of evaluating per-warp.
#blocked_non_uniform = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_non_uniform_op_fallback_2bar
  // CHECK: nvvm.barrier0
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_non_uniform_op_fallback_2bar(%arg0: tensor<64x16xi32, #blocked_non_uniform>) -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_non_uniform}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %tid = nvvm.read.ptx.sreg.tid.x : i32
      %s = arith.addi %a, %b : i32
      %r = arith.addi %s, %tid : i32
      tt.reduce.return %r : i32
    }) : (tensor<64x16xi32, #blocked_non_uniform>) -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_non_uniform}>>
    tt.return %0 : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked_non_uniform}>>
  }
}
