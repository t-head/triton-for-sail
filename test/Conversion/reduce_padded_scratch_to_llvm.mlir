// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-triton-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-ppu --convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s

// Case 1: 2-barrier inter-warp f32 reduction (8 warps along axis 0, 32
// non-axis lanes -> 8-way bank conflict without padding). Verify 2304-byte
// scratch allocation (9 * 64 * 4B), stride-9 addressing for initial shared
// stores and final shared loads, and padded offset (off + (off >> 3)) used by
// accumulation shared loads and stores.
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
  // Inter-warp accumulation uses padded offset `off + (off >> 3)` for load & store:
  // CHECK: %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK: %[[SHIFT:.*]] = llvm.lshr %[[TID:.*]], %[[C3]] : i32
  // CHECK: %[[PAD_OFF:.*]] = llvm.add %[[TID]], %[[SHIFT]] : i32
  // CHECK: %[[ACC_LD_PTR:.*]] = llvm.getelementptr {{.*}}[%[[PAD_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: ld.shared{{.*}}%[[ACC_LD_PTR]]
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: %[[ACC_ST_PTR:.*]] = llvm.getelementptr {{.*}}[%[[PAD_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: st.shared{{.*}}%[[ACC_ST_PTR]]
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
// single-barrier loads, and scalar f32 loads (no misaligned vector loads on the
// odd stride-9 offset).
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
  // CHECK-NOT: vector<4xi32>
  // CHECK-NOT: vector<2xi32>
  // CHECK: %[[C9_LD:.*]] = llvm.mlir.constant(9 : i32) : i32
  // CHECK: %[[LD_MUL:.*]] = llvm.mul {{.*}}, %[[C9_LD]] : i32
  // CHECK: %[[LD_OFF:.*]] = llvm.add %[[LD_MUL]], {{.*}} : i32
  // CHECK: %[[LD_BASE:.*]] = llvm.getelementptr {{.*}}[%[[LD_OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
  // CHECK: llvm.load %[[LD_BASE]] : !llvm.ptr<3> -> f32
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
// * 4B), not 2560 bytes, and must not emit stride-5 addressing or padding shift.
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
