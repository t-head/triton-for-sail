// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-triton-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-ppu --convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s

// Case 1: 2-barrier inter-warp f32 reduction (8 warps along axis 0, 32
// non-axis lanes -> 8-way bank conflict without padding). Verify 2304-byte
// scratch allocation (9 * 64 * 4B), stride-9 addressing for initial shared
// stores and final shared loads, and padded offset (off + (off >> 3)) used by
// BOTH accumulation rounds (elems=512, numThreads=256 -> 2 rounds).
#blocked_pad = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 2304 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_padded_scratch_2bar
  // Initial warp-partial store uses stride-9 addressing:
  // CHECK: %[[C9_ST:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: %[[ST_MUL:.*]] = llvm.mul {{.*}}, %[[C9_ST]] : i32
  // CHECK: %[[ST_OFF:.*]] = llvm.add %[[ST_MUL]], {{.*}} : i32
  // CHECK: %[[ST_PTR:.*]] = llvm.getelementptr {{.*}}[%[[ST_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: st.shared{{.*}}%[[ST_PTR]]
  // CHECK: nvvm.barrier0
  // Round 0 accumulation uses padded offset `tid + (tid >> 3)` for load & store:
  // CHECK: %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK: %[[SHIFT0:.*]] = llvm.lshr %[[TID:.*]], %[[C3]] : i32
  // CHECK: %[[PAD_OFF0:.*]] = llvm.add %[[TID]], %[[SHIFT0]] : i32
  // CHECK: %[[ACC_LD_PTR0:.*]] = llvm.getelementptr {{.*}}[%[[PAD_OFF0]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: ld.shared{{.*}}%[[ACC_LD_PTR0]]
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: %[[ACC_ST_PTR0:.*]] = llvm.getelementptr {{.*}}[%[[PAD_OFF0]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: st.shared{{.*}}%[[ACC_ST_PTR0]]
  // Round 1 accumulation advances logical offset by numThreads (256) then pads:
  // CHECK: %[[C256:.*]] = llvm.mlir.constant(256 : i32) : i32
  // CHECK: %[[OFF1:.*]] = llvm.add %[[TID]], %[[C256]] : i32
  // CHECK: %[[C3_1:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK: %[[SHIFT1:.*]] = llvm.lshr %[[OFF1]], %[[C3_1]] : i32
  // CHECK: %[[PAD_OFF1:.*]] = llvm.add %[[OFF1]], %[[SHIFT1]] : i32
  // CHECK: %[[ACC_LD_PTR1:.*]] = llvm.getelementptr {{.*}}[%[[PAD_OFF1]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: ld.shared{{.*}}%[[ACC_LD_PTR1]]
  // CHECK: %[[ACC_ST_PTR1:.*]] = llvm.getelementptr {{.*}}[%[[PAD_OFF1]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: st.shared{{.*}}%[[ACC_ST_PTR1]]
  // CHECK: nvvm.barrier0
  // Final result load uses stride-9 addressing:
  // CHECK: %[[C9_LD:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: %[[LD_MUL:.*]] = llvm.mul {{.*}}, %[[C9_LD]] : i32
  // CHECK: %[[LD_OFF:.*]] = llvm.add %[[LD_MUL]], {{.*}} : i32
  // CHECK: %[[LD_PTR:.*]] = llvm.getelementptr {{.*}}[%[[LD_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: llvm.load %[[LD_PTR]] : !llvm.ptr<3> -> f32
  tt.func private @reduce_padded_scratch_2bar(%arg0: tensor<64x64xf32, #blocked_pad>, %bias: f32) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_pad}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %s = arith.addf %arg1, %arg2 : f32
      %1 = arith.addf %s, %bias : f32
      tt.reduce.return %1 : f32
    }) : (tensor<64x64xf32, #blocked_pad>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_pad}>>
    tt.return %0 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_pad}>>
  }
}

// -----

// Case 2: 1-barrier inter-warp f32 reduction with padded stride 9. Verify
// 2304-byte scratch allocation, stride-9 addressing for both initial stores and
// single-barrier loads, and scalar f32 loads (no misaligned vector loads across
// the entire load region before llvm.return).
#blocked_pad_1bar = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 2304 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_padded_scratch_1bar
  // CHECK: %[[C9_ST:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: %[[ST_MUL:.*]] = llvm.mul {{.*}}, %[[C9_ST]] : i32
  // CHECK: %[[ST_OFF:.*]] = llvm.add %[[ST_MUL]], {{.*}} : i32
  // CHECK: %[[ST_PTR:.*]] = llvm.getelementptr {{.*}}[%[[ST_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: st.shared{{.*}}%[[ST_PTR]]
  // CHECK: nvvm.barrier0
  // CHECK: %[[C9_LD:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: %[[LD_MUL:.*]] = llvm.mul {{.*}}, %[[C9_LD]] : i32
  // CHECK: %[[LD_OFF:.*]] = llvm.add %[[LD_MUL]], {{.*}} : i32
  // CHECK: %[[LD_BASE:.*]] = llvm.getelementptr {{.*}}[%[[LD_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK-NOT: vector<4xi32>
  // CHECK-NOT: vector<2xi32>
  // CHECK: llvm.load %[[LD_BASE]] : !llvm.ptr<3> -> f32
  // CHECK-COUNT-15: llvm.load {{.*}} : !llvm.ptr<3> -> f32
  // CHECK-NOT: vector<4xi32>
  // CHECK-NOT: vector<2xi32>
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_padded_scratch_1bar(%arg0: tensor<64x64xf32, #blocked_pad_1bar>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_pad_1bar}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<64x64xf32, #blocked_pad_1bar>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_pad_1bar}>>
    tt.return %0 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_pad_1bar}>>
  }
}

// -----

// Case 3: Negative test — already conflict-free layout (f32 128x128 axis=1,
// threadsPerWarp=[1,32], warpsPerCTA=[1,4] -> only 1 active writer lane per
// warp and broadcast final loads). Must remain unpadded at 2048 bytes (4 * 128
// * 4B), not 2560 bytes, and must not emit padding shift.
#blocked_nopad = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 2048 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_conflict_free_unpadded
  // CHECK: %[[ST_MUL:.*]] = llvm.mul {{.*}}, %{{.*}} : i32
  // CHECK-NEXT: %[[ST_OFF:.*]] = llvm.add %[[ST_MUL]], {{.*}} : i32
  // CHECK-NEXT: %[[ST_PTR:.*]] = llvm.getelementptr {{.*}}[%[[ST_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: st.shared{{.*}}%[[ST_PTR]]
  // CHECK: nvvm.barrier0
  // CHECK-NOT: llvm.lshr
  // CHECK: ld.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_conflict_free_unpadded(%arg0: tensor<128x128xf32, #blocked_nopad>, %bias: f32) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked_nopad}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %s = arith.addf %arg1, %arg2 : f32
      %1 = arith.addf %s, %bias : f32
      tt.reduce.return %1 : f32
    }) : (tensor<128x128xf32, #blocked_nopad>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked_nopad}>>
    tt.return %0 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked_nopad}>>
  }
}

// -----

// Case 4 (PR #290 P1-1 reproducer): < 4B element type (f16, 4 warps, 1-barrier)
// must NOT apply +1 element (2B < 4B bank width) padding, which fails to remove
// 2-way bank conflicts while breaking vectorized 64-bit loads.
#blocked_f16_4w = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 512 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_f16_4warp_1bar_unpadded
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.load {{.*}} {alignment = 8 : i64} : !llvm.ptr<3> -> vector<4xi16>
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_f16_4warp_1bar_unpadded(%arg0: tensor<64x64xf16, #blocked_f16_4w>) -> tensor<64xf16, #ttg.slice<{dim = 0, parent = #blocked_f16_4w}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f16, %arg2: f16):
      %1 = arith.addf %arg1, %arg2 : f16
      tt.reduce.return %1 : f16
    }) : (tensor<64x64xf16, #blocked_f16_4w>) -> tensor<64xf16, #ttg.slice<{dim = 0, parent = #blocked_f16_4w}>>
    tt.return %0 : tensor<64xf16, #ttg.slice<{dim = 0, parent = #blocked_f16_4w}>>
  }
}

// -----

// Case 5 (PR #290 P1-1 reproducer): < 4B element type (i8, 8 warps, 1-barrier)
// must NOT apply +1 byte padding, preserving 512B scratch and vectorized loads.
#blocked_i8_8w = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 512 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_i8_8warp_1bar_unpadded
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi32>
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_i8_8warp_1bar_unpadded(%arg0: tensor<64x64xi8, #blocked_i8_8w>) -> tensor<64xi8, #ttg.slice<{dim = 0, parent = #blocked_i8_8w}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: i8, %arg2: i8):
      %1 = arith.addi %arg1, %arg2 : i8
      tt.reduce.return %1 : i8
    }) : (tensor<64x64xi8, #blocked_i8_8w>) -> tensor<64xi8, #ttg.slice<{dim = 0, parent = #blocked_i8_8w}>>
    tt.return %0 : tensor<64xi8, #ttg.slice<{dim = 0, parent = #blocked_i8_8w}>>
  }
}

// -----

// Case 6 (PR #290 P1-2 reproducer): sizePerThread=[1,4] with threadsPerWarp=[8,4],
// warpsPerCTA=[8,1] -> 4 active lanes access columns {0,4,8,12} with byte stride
// 4 * 8 * 4B = 128B (all 4 lanes hit bank 0 = 4-way conflict!). Must pad to
// stride 9 (2304B).
#blocked_contig4 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 2304 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_contig4_8warp_padded
  // CHECK: %[[C9_ST:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: llvm.mul {{.*}}, %[[C9_ST]] : i32
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_contig4_8warp_padded(%arg0: tensor<64x64xf32, #blocked_contig4>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_contig4}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<64x64xf32, #blocked_contig4>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_contig4}>>
    tt.return %0 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_contig4}>>
  }
}

// -----

// Case 7 (PR #290 P1-2 reproducer): standard 4-warp 64x32 f32 reduction
// (32 active lanes * stride 4 * 4B = 512B -> 4-way bank conflict, even though
// unpadded product(smemShape) = 128 < 256). Must pad to stride 5 (640B).
#blocked_4w_32 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 640 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_4warp_64x32_f32_padded
  // CHECK: llvm.fadd
  // CHECK: %[[C5_ST:.*]] = llvm.mlir.constant(5 : i32) : i32
  // CHECK-NEXT: llvm.mul {{.*}}, %[[C5_ST]] : i32
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_4warp_64x32_f32_padded(%arg0: tensor<64x32xf32, #blocked_4w_32>) -> tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked_4w_32}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<64x32xf32, #blocked_4w_32>) -> tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked_4w_32}>>
    tt.return %0 : tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked_4w_32}>>
  }
}

// -----

// Case 8 (PR #290 P1-3 coverage): multi-operand (f32, i32) argmax padded
// reduction -> 2 * 9 * 64 * 4B = 4608B scratch, stride-9 addressing for both
// operands.
#blocked_argmax = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 4608 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_multi_operand_argmax_padded
  // CHECK: %[[C9_ST:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: llvm.mul {{.*}}, %[[C9_ST]] : i32
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK-NOT: vector<4xi32>
  // CHECK-NOT: vector<2xi32>
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> f32
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i32
  // CHECK-NOT: vector<4xi32>
  // CHECK-NOT: vector<2xi32>
  // CHECK: llvm.return
  tt.func private @reduce_multi_operand_argmax_padded(%vals: tensor<64x64xf32, #blocked_argmax>, %idxs: tensor<64x64xi32, #blocked_argmax>) -> (tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_argmax}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_argmax}>>) {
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
    }) : (tensor<64x64xf32, #blocked_argmax>, tensor<64x64xi32, #blocked_argmax>) -> (tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_argmax}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_argmax}>>)
    tt.return %0#0, %0#1 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #blocked_argmax}>>, tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_argmax}>>
  }
}

// -----

// Case 9 (Carbon verification counterexample): when baseBytes = contig *
// prefixElems * elemBytes is already a multiple of 128B (here 3D inner dim
// smemShape[1]=32, elemBytes=4B -> baseBytes=128B), +1 element padding gives
// zero bank-conflict reduction while breaking 1-barrier vectorized loads and
// inflating SMEM from 16384B to 20480B. Must stay unpadded at 16384B with
// vector<4xi32> loads.
#blocked_3d_mod128 = #ttg.blocked<{sizePerThread = [1, 8, 1], threadsPerWarp = [1, 1, 32], warpsPerCTA = [4, 2, 1], order = [1, 2, 0]}>
// CHECK: module attributes {{{.*}}ttg.shared = 16384 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_3d_base_mod128_unpadded
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi32>
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_3d_base_mod128_unpadded(%arg0: tensor<4x32x32xf32, #blocked_3d_mod128>) -> tensor<32x32xf32, #ttg.slice<{dim = 0, parent = #blocked_3d_mod128}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<4x32x32xf32, #blocked_3d_mod128>) -> tensor<32x32xf32, #ttg.slice<{dim = 0, parent = #blocked_3d_mod128}>>
    tt.return %0 : tensor<32x32xf32, #ttg.slice<{dim = 0, parent = #blocked_3d_mod128}>>
  }
}

// -----

// Case 10 (Review reproducer): non-contiguous lane bases (`lane` skips 16 and
// jumps to 32) on 2x64 f32 axis-0 reduction. Columns 0..15 and 32..47 alias
// modulo 32 for both W=2 and W+1=3 (16 distinct banks in both cases). Must
// stay unpadded at 512B and preserve vectorized 1-barrier loads (vector<2xi32>).
#linear_noncontig_2w = #ttg.linear<{register = [[0, 16]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 32]], warp = [[1, 0]], block = []}>
// CHECK: module attributes {{{.*}}ttg.shared = 512 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_noncontiguous_lane_linear_2w_unpadded
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi32>
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_noncontiguous_lane_linear_2w_unpadded(%arg0: tensor<2x64xf32, #linear_noncontig_2w>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #linear_noncontig_2w}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<2x64xf32, #linear_noncontig_2w>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #linear_noncontig_2w}>>
    tt.return %0 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #linear_noncontig_2w}>>
  }
}

// -----

// Case 11: Same non-contiguous lane bases with 4 warps (4x64 f32, W=4).
// W=4 collapses the 16 unique columns mod 32 into 8 banks, while W+1=5
// restores all 16 banks (16 > 8), so padding to stride 5 (1280B) IS applied.
#linear_noncontig_4w = #ttg.linear<{register = [[0, 16]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 32]], warp = [[1, 0], [2, 0]], block = []}>
// CHECK: module attributes {{{.*}}ttg.shared = 1280 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_noncontiguous_lane_linear_4w_padded
  // CHECK: st.shared
  // CHECK: nvvm.barrier0
  // CHECK: llvm.xor
  // CHECK: %[[C5_LD:.*]] = llvm.mlir.constant(5 : i32) : i32
  // CHECK-NEXT: %[[LD_MUL:.*]] = llvm.mul {{.*}}, %[[C5_LD]] : i32
  // CHECK-NEXT: %[[LD_OFF:.*]] = llvm.add %[[LD_MUL]], {{.*}} : i32
  // CHECK-NEXT: %[[LD_PTR:.*]] = llvm.getelementptr {{.*}}[%[[LD_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK-NOT: vector<4xi32>
  // CHECK-NOT: vector<2xi32>
  // CHECK: llvm.load %[[LD_PTR]] : !llvm.ptr<3> -> f32
  // CHECK-NOT: nvvm.barrier0
  // CHECK: llvm.return
  tt.func private @reduce_noncontiguous_lane_linear_4w_padded(%arg0: tensor<4x64xf32, #linear_noncontig_4w>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #linear_noncontig_4w}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<4x64xf32, #linear_noncontig_4w>) -> tensor<64xf32, #ttg.slice<{dim = 0, parent = #linear_noncontig_4w}>>
    tt.return %0 : tensor<64xf32, #ttg.slice<{dim = 0, parent = #linear_noncontig_4w}>>
  }
}
