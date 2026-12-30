// RUN: triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s
// RUN: triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=LLVM

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @read_only_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0 {read}
  tt.func @read_only_tma_store_wait() {
    ttpg.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }

  // CHECK-LABEL: llvm.func @full_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0{{$}}
  tt.func @full_tma_store_wait() {
    ttpg.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @fp8e4m3_to_bf16
  // CHECK: ppu.cvt.rn.f16x2.e4m3x2
  // CHECK: ppu.shr.b32
  // CHECK: ppu.cvt.rn.bf16x2.f32
  // CHECK-NOT: ppu.cvt.bf16.f16
  tt.func @fp8e4m3_to_bf16(%arg0: tensor<256xf8E4M3FN, #blocked>) {
    %0 = tt.fp_to_fp %arg0 : tensor<256xf8E4M3FN, #blocked> -> tensor<256xbf16, #blocked>
    tt.return
  }
}

// -----

#blocked_scalar = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked_uniform = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_per_lane = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @reduce_to_uniform
  // CHECK: ppu.to.uniform.b32
  tt.func @reduce_to_uniform(%arg0: tensor<128x4xi32, #blocked_uniform>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: i32, %arg2: i32):
      %1 = arith.addi %arg1, %arg2 : i32
      tt.reduce.return %1 : i32
    }) {axis = 1 : i32} : (tensor<128x4xi32, #blocked_uniform>) -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked_uniform}>>
    tt.return
  }

  // CHECK-LABEL: llvm.func @reduce_scalar_to_uniform
  // CHECK: ppu.to.uniform.b32
  tt.func @reduce_scalar_to_uniform(%arg0: tensor<128xi32, #blocked_scalar>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: i32, %arg2: i32):
      %1 = arith.addi %arg1, %arg2 : i32
      tt.reduce.return %1 : i32
    }) {allocation.offset = 0 : i32, axis = 0 : i32} : (tensor<128xi32, #blocked_scalar>) -> i32
    tt.return
  }

  // CHECK-LABEL: llvm.func @reduce_per_lane
  // CHECK-NOT: ppu.to.uniform
  // CHECK: llvm.return
  tt.func @reduce_per_lane(%arg0: tensor<128x4xi32, #blocked_per_lane>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: i32, %arg2: i32):
      %1 = arith.addi %arg1, %arg2 : i32
      tt.reduce.return %1 : i32
    }) {axis = 1 : i32} : (tensor<128x4xi32, #blocked_per_lane>) -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked_per_lane}>>
    tt.return
  }

  // CHECK-LABEL: llvm.func @reduce_scalar_i16_to_uniform
  // CHECK: llvm.zext {{.*}} : i16 to i32
  // CHECK: ppu.to.uniform.b32
  // CHECK: llvm.trunc {{.*}} : i32 to i16
  tt.func @reduce_scalar_i16_to_uniform(%arg0: tensor<128xi16, #blocked_scalar>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: i16, %arg2: i16):
      %1 = arith.addi %arg1, %arg2 : i16
      tt.reduce.return %1 : i16
    }) {allocation.offset = 0 : i32, axis = 0 : i32} : (tensor<128xi16, #blocked_scalar>) -> i16
    tt.return
  }

  // CHECK-LABEL: llvm.func @reduce_scalar_f16_to_uniform
  // CHECK: llvm.bitcast {{.*}} : f16 to i16
  // CHECK: llvm.zext {{.*}} : i16 to i32
  // CHECK: ppu.to.uniform.b32
  // CHECK: llvm.trunc {{.*}} : i32 to i16
  // CHECK: llvm.bitcast {{.*}} : i16 to f16
  tt.func @reduce_scalar_f16_to_uniform(%arg0: tensor<128xf16, #blocked_scalar>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: f16, %arg2: f16):
      %1 = arith.addf %arg1, %arg2 : f16
      tt.reduce.return %1 : f16
    }) {allocation.offset = 0 : i32, axis = 0 : i32} : (tensor<128xf16, #blocked_scalar>) -> f16
    tt.return
  }

  // CHECK-LABEL: llvm.func @reduce_scalar_i64_to_uniform
  // CHECK: ppu.to.uniform.b64
  // LLVM-LABEL: llvm.func @reduce_scalar_i64_to_uniform
  // LLVM: llvm.inline_asm {{.*}}"=l,l"
  tt.func @reduce_scalar_i64_to_uniform(%arg0: tensor<128xi64, #blocked_scalar>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: i64, %arg2: i64):
      %1 = arith.addi %arg1, %arg2 : i64
      tt.reduce.return %1 : i64
    }) {allocation.offset = 0 : i32, axis = 0 : i32} : (tensor<128xi64, #blocked_scalar>) -> i64
    tt.return
  }

  // CHECK-LABEL: llvm.func @reduce_scalar_f64_to_uniform
  // CHECK: llvm.bitcast {{.*}} : f64 to i64
  // CHECK: ppu.to.uniform.b64
  // CHECK: llvm.bitcast {{.*}} : i64 to f64
  tt.func @reduce_scalar_f64_to_uniform(%arg0: tensor<128xf64, #blocked_scalar>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: f64, %arg2: f64):
      %1 = arith.addf %arg1, %arg2 : f64
      tt.reduce.return %1 : f64
    }) {allocation.offset = 0 : i32, axis = 0 : i32} : (tensor<128xf64, #blocked_scalar>) -> f64
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu_ldmatrix_additive_strides
  // LLVM-LABEL: llvm.func @ppu_ldmatrix_additive_strides
  // LLVM-NOT: llvm.ptrtoint
  // LLVM: llvm.inline_asm {{.*}} : (!llvm.ptr<3>)
  tt.func @ppu_ldmatrix_additive_strides(%src: !ttg.memdesc<64x128xf16, #shared, #smem>, %dst: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>) {
    // CHECK: [[OFFSET0:%.*]] = llvm.add [[BASE:%.*]],
    // CHECK: llvm.getelementptr {{.*}}[[OFFSET0]]
    // CHECK: ppug.ppu_ldmatrix
    // CHECK: [[OFFSET1:%.*]] = llvm.add [[BASE]],
    // CHECK: llvm.getelementptr {{.*}}[[OFFSET1]]
    // CHECK: ppug.ppu_ldmatrix
    %0 = ttg.local_load %src : !ttg.memdesc<64x128xf16, #shared, #smem> -> tensor<64x128xf16, #dot_a>
    ttg.local_store %0, %dst : tensor<64x128xf16, #dot_a> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked_packed_reduce = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @reduce_addf_f16_inthread_packed
  // The axis-1 reduction is fully in-thread, so cap90 must combine the fp16
  // pairs as packed vector adds rather than scalar f16 adds.
  // CHECK: llvm.fadd {{.*}} : vector<2xf16>
  tt.func @reduce_addf_f16_inthread_packed(%arg0: tensor<128x8xf16, #blocked_packed_reduce>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: f16, %arg2: f16):
      %1 = arith.addf %arg1, %arg2 : f16
      tt.reduce.return %1 : f16
    }) {axis = 1 : i32} : (tensor<128x8xf16, #blocked_packed_reduce>) -> tensor<128xf16, #ttg.slice<{dim = 1, parent = #blocked_packed_reduce}>>
    tt.return
  }
}

// -----

#blocked_packed_reduce_bf16 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @reduce_addf_bf16_inthread_packed
  // bf16 takes the same packed path as f16.
  // CHECK: llvm.fadd {{.*}} : vector<2xbf16>
  tt.func @reduce_addf_bf16_inthread_packed(%arg0: tensor<128x8xbf16, #blocked_packed_reduce_bf16>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg1: bf16, %arg2: bf16):
      %1 = arith.addf %arg1, %arg2 : bf16
      tt.reduce.return %1 : bf16
    }) {axis = 1 : i32} : (tensor<128x8xbf16, #blocked_packed_reduce_bf16>) -> tensor<128xbf16, #ttg.slice<{dim = 1, parent = #blocked_packed_reduce_bf16}>>
    tt.return
  }
}
