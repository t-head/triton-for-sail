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
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @local_atomic_scatter_fadd_f16
  // CHECK: ppu.atom.shared.cta.relaxed.add.noftz.f16
  tt.func @local_atomic_scatter_fadd_f16(%arg0: tensor<1xi32, #blocked>, %arg1: tensor<1xf16, #blocked>) {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xf16, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw fadd, %0[%arg0], %arg1 {allocation.offset = 4 : i32, axis = 0 : i32} : (!ttg.memdesc<1xf16, #shared, #smem, mutable>, tensor<1xf16, #blocked>, tensor<1xi32, #blocked>) -> tensor<1xf16, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 2 : i32} : () -> !ttg.memdesc<1xf16, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xf16, #blocked> -> !ttg.memdesc<1xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_descriptor_argument
  // CHECK-SAME: llvm.byval = !llvm.array<128 x i8>
  // CHECK-SAME: nvvm.grid_constant
  tt.func public @tma_descriptor_argument(%desc: !tt.tensordesc<16x16xf16, #shared>) {
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @experimental_lock_release
  // CHECK-NOT: atom.global.release.gpu.exch.b32
  // CHECK: llvm.atomicrmw xchg
  tt.func @experimental_lock_release(%lock: !tt.ptr<i32>, %pred: i1) {
    tti.experimental_lock_release %lock, %pred : !tt.ptr<i32>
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

#mma_133 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#shared_133a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#shared_133b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 8}>
#lin_s133 = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[16, 0], [32, 0]], block = []}>
#lin_sb133 = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[0, 0], [0, 0]], block = []}>
#smem_133 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu_wgmma133_fp8_shared_scale_word
  // Verify the 3 WGMMA-133 chunks (k48, k48, k32) reuse the same packed 32-bit
  // scale word with byteId sequence 0, 3, 3.
  // CHECK: ppug.wgmma_scaled
  // CHECK: ppug.wgmma_scaled
  // CHECK: ppug.wgmma_scaled
  tt.func @ppu_wgmma133_fp8_shared_scale_word(
      %a: !ttg.memdesc<64x128xf8E4M3FN, #shared_133a, #smem_133>,
      %b: !ttg.memdesc<128x16xf8E4M3FN, #shared_133b, #smem_133>,
      %sa: tensor<64x4xi8, #lin_s133>,
      %sb: tensor<16x4xi8, #lin_sb133>,
      %acc: tensor<64x16xf32, #mma_133>,
      %out: !tt.ptr<f32>) {
    %d = ttpg.warp_group_dot_scaled %a scale %sa, %b scale %sb, %acc, lhs = e4m3 rhs = e4m3 : !ttg.memdesc<64x128xf8E4M3FN, #shared_133a, #smem_133> * !ttg.memdesc<128x16xf8E4M3FN, #shared_133b, #smem_133> -> tensor<64x16xf32, #mma_133>, tensor<64x4xi8, #lin_s133>, tensor<16x4xi8, #lin_sb133>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>, #mma_133>
    tt.store %ptrs, %d : tensor<64x16x!tt.ptr<f32>, #mma_133>
    tt.return
  }
}
