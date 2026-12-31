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

#mma_wait = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @wgmma_wait_group_nonzero_pendings
  // LLVM-LABEL: llvm.func @wgmma_wait_group_nonzero_pendings
  // LLVM: llvm.inline_asm has_side_effects asm_dialect = att "wgmma.wait_group.sync.aligned 1;", ""{{.*}}: () -> ()
  tt.func @wgmma_wait_group_nonzero_pendings(%acc: tensor<64x64xf32, #mma_wait>, %out: !tt.ptr<f32>) {
    %0 = ttpg.warp_group_dot_wait %acc {pendings = 1 : i32, warpGroupLocal} : tensor<64x64xf32, #mma_wait>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #mma_wait>
    tt.store %ptrs, %0 : tensor<64x64x!tt.ptr<f32>, #mma_wait>
    tt.return
  }
}

// -----

#bar_mc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#shared_mc = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, CGALayout = [[0, 0]]}>
#smem_mc = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_multicast_and_cluster_arrive
  // CHECK: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
  // CHECK: mapa.shared::cluster.u32
  // CHECK: mbarrier.arrive.shared::cluster.b64
  tt.func @tma_multicast_and_cluster_arrive(
      %desc: !tt.tensordesc<64x128xf8E4M3FN, #shared_mc>,
      %bar: !ttg.memdesc<2xi64, #bar_mc, #smem_mc, mutable>,
      %dst: !ttg.memdesc<64x128xf8E4M3FN, #shared_mc, #smem_mc, mutable>,
      %pred: i1) {
    %c0 = arith.constant 0 : i32
    ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %dst, %bar, %pred {ppu.tma_multicast} : !tt.tensordesc<64x128xf8E4M3FN, #shared_mc>, !ttg.memdesc<2xi64, #bar_mc, #smem_mc, mutable> -> !ttg.memdesc<64x128xf8E4M3FN, #shared_mc, #smem_mc, mutable>
    ttpg.arrive_barrier %bar, 128 {ppu.cluster_arrive = 2 : i32} : !ttg.memdesc<2xi64, #bar_mc, #smem_mc, mutable>
    tt.return
  }
}
