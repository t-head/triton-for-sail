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

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @insert_mbarrier_cluster_init_sync
  // CHECK: nvvm.elect.sync
  // CHECK: fence.mbarrier_init.release.cluster
  // CHECK: nvvm.cluster.arrive.relaxed
  // CHECK-NEXT: nvvm.cluster.wait
  tt.func @insert_mbarrier_cluster_init_sync() {
    %c0 = arith.constant 0 : i32
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#subviewBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#subviewOwnerBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[1, 0]]}>
#subviewShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // One barrier protects reused shared storage and one protects kernel exit.
  // CHECK-LABEL: llvm.func @cluster_barrier_for_remote_local_load
  // CHECK: nvvm.mapa
  // CHECK-COUNT-2: nvvm.cluster.arrive
  tt.func @cluster_barrier_for_remote_local_load(
      %replacement: tensor<4x32xi32, #subviewOwnerBlocked>) {
    %parent = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %remote = ttg.memdesc_subslice %parent [2, 0] : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable> -> !ttg.memdesc<2x32xi32, #subviewShared, #smem, mutable, 4x32>
    %loaded = ttg.local_load %remote : !ttg.memdesc<2x32xi32, #subviewShared, #smem, mutable, 4x32> -> tensor<2x32xi32, #subviewBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement {allocation.offset = 0 : i32} : (tensor<4x32xi32, #subviewOwnerBlocked>) -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    tt.return
  }
}

// -----

#broadcastBarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @broadcast_barrier_init_inval
  // CHECK: ppug.cluster_id
  // CHECK: mbarrier.init.shared::cta.b64 [$1], 2
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: mbarrier.inval.shared::cta.b64
  tt.func @broadcast_barrier_init_inval() {
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    ttpg.inval_barrier %bar : !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    tt.return
  }
}

// -----

#broadcastBarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @broadcast_barrier_expect
  // CHECK-NOT: ppug.cluster_id
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: mbarrier.arrive.expect_tx.shared::cluster.b64
  tt.func @broadcast_barrier_expect(%pred: i1) {
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    ttpg.barrier_expect %bar, 16384, %pred : !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    tt.return
  }
}

// -----

#broadcastBarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @broadcast_barrier_arrive_wait
  // CHECK-NOT: ppug.cluster_id
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: mbarrier.arrive.shared::cluster.b64
  // CHECK: ppug.cluster_id
  // CHECK: mbarrier.try_wait.parity.shared.b64
  tt.func @broadcast_barrier_arrive_wait(%phase: i32) {
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    ttpg.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    ttpg.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #broadcastBarrier, #smem, mutable>
    tt.return
  }
}

// -----

#broadcastBarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#tmaShared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_copy_broadcast_barrier
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
  tt.func @tma_copy_broadcast_barrier(%tma: !tt.tensordesc<128x128xf32, #tmaShared>, %alloc: !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #broadcastBarrier, #smem>, %pred: i1) {
    ttpg.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<128x128xf32, #tmaShared>, !ttg.memdesc<1xi64, #broadcastBarrier, #smem> -> !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>
    tt.return
  }
}

// -----

#broadcastBarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#tmaShared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_copy_multicast
  // CHECK: %[[CTA_ID:.+]] = ppug.cluster_id
  // CHECK: %[[BROADCAST_BITS:.+]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: %[[CTA_IN_GROUP:.+]] = llvm.and %[[CTA_ID]], %[[BROADCAST_BITS]] : i32
  // CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[IS_LEADER:.+]] = llvm.icmp "eq" %[[CTA_IN_GROUP]], %[[ZERO]] : i32
  // CHECK: llvm.and {{.*}}, %[[IS_LEADER]] : i1
  // CHECK: %[[PATTERN:.+]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK-NEXT: %[[MASK:.+]] = llvm.shl %[[PATTERN]], {{.*}} : i32
  // CHECK: @$0 cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [$1], [$2, {$3, $4}], [$5], $6;
  // CHECK-SAME: "b,r,l,r,r,r,h" {{.*}}%[[MASK]]
  tt.func @tma_copy_multicast(%tma: !tt.tensordesc<128x128xf32, #tmaShared>, %alloc: !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #broadcastBarrier, #smem>, %pred: i1) {
    ttpg.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred {multicast} : !tt.tensordesc<128x128xf32, #tmaShared>, !ttg.memdesc<1xi64, #broadcastBarrier, #smem> -> !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>
    tt.return
  }
}

// -----

#perCTABarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmaShared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_multicast_requires_mbarrier_init_sync
  // CHECK: fence.mbarrier_init.release.cluster
  // CHECK: nvvm.cluster.arrive.relaxed
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
  tt.func @tma_multicast_requires_mbarrier_init_sync(%tma: !tt.tensordesc<128x128xf32, #tmaShared>, %alloc: !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>, %x: i32, %pred: i1) {
    %barrier = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable>
    ttpg.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable>
    ttpg.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred {multicast} : !tt.tensordesc<128x128xf32, #tmaShared>, !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable> -> !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: llvm.func @tma_without_multicast_skips_mbarrier_init_sync
  // CHECK-NOT: fence.mbarrier_init.release.cluster
  // CHECK: cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes
  tt.func @tma_without_multicast_skips_mbarrier_init_sync(%tma: !tt.tensordesc<128x128xf32, #tmaShared>, %alloc: !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>, %x: i32, %pred: i1) {
    %barrier = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable>
    ttpg.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable>
    ttpg.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<128x128xf32, #tmaShared>, !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable> -> !ttg.memdesc<128x128xf32, #tmaShared, #smem, mutable>
    tt.return
  }
}

// -----

#blockedSrc = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[1, 0]]}>
#blockedDst = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#tmaShared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#perCTABarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_multicast_cluster_barrier
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
  tt.func @tma_multicast_cluster_barrier(%input: tensor<64x128xf16, #blockedSrc>, %desc: !tt.tensordesc<64x128xf16, #tmaShared>, %barrier: !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable>, %pred: i1) {
    %c0 = arith.constant 0 : i32
    %cvt = ttg.convert_layout %input {allocation.offset = 0 : i32} : tensor<64x128xf16, #blockedSrc> -> tensor<64x128xf16, #blockedDst>
    %dst = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64x128xf16, #tmaShared, #smem, mutable>
    ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %dst, %barrier, %pred {multicast} : !tt.tensordesc<64x128xf16, #tmaShared>, !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable> -> !ttg.memdesc<64x128xf16, #tmaShared, #smem, mutable>
    ttpg.wait_barrier %barrier, %c0 deps %dst : !ttg.memdesc<2xi64, #perCTABarrier, #smem, mutable>, !ttg.memdesc<64x128xf16, #tmaShared, #smem, mutable>
    ttg.local_dealloc %dst : !ttg.memdesc<64x128xf16, #tmaShared, #smem, mutable>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_load_remote_cta
  // CHECK: nvvm.mapa
  // CHECK: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
  tt.func @tma_load_remote_cta(%desc: !tt.tensordesc<128x64xi32, #shared>, %parent: !ttg.memdesc<256x64xi32, #shared, #smem, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #smem>, %x: i32, %pred: i1) {
    %view = ttg.memdesc_subslice %parent [128, 0] : !ttg.memdesc<256x64xi32, #shared, #smem, mutable> -> !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>
    ttpg.async_tma_copy_global_to_local %desc[%x, %x] %view, %bar, %pred : !tt.tensordesc<128x64xi32, #shared>, !ttg.memdesc<2xi64, #barrier, #smem> -> !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>
    tt.return
  }
}

// -----

#broadcastBarrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[1, 0]]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_gather_remote_cta_broadcast_barrier
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: nvvm.mapa
  // CHECK: cp.async.bulk.tensor.2d.tile::gather4.shared::cluster.global.mbarrier::complete_tx::bytes
  tt.func @tma_gather_remote_cta_broadcast_barrier(%desc: !tt.tensordesc<1x64xi32, #shared>, %parent: !ttg.memdesc<256x64xi32, #shared, #smem, mutable>, %bar: !ttg.memdesc<2xi64, #broadcastBarrier, #smem>, %indices: tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, %y: i32, %pred: i1) {
    %view = ttg.memdesc_subslice %parent [128, 0] : !ttg.memdesc<256x64xi32, #shared, #smem, mutable> -> !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>
    ttpg.async_tma_gather %desc[%indices, %y] %view, %bar, %pred : !tt.tensordesc<1x64xi32, #shared>, tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, i32, !ttg.memdesc<2xi64, #broadcastBarrier, #smem>, !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>, i1
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_scatter_broadcast_two_ctas
  // CHECK: %[[CTA:.+]] = ppug.cluster_id
  // CHECK: %[[MASK:.+]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: %[[CTA_IN_GROUP:.+]] = llvm.and %[[CTA]], %[[MASK]] : i32
  // CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[IS_LEADER:.+]] = llvm.icmp "eq" %[[CTA_IN_GROUP]], %[[ZERO]] : i32
  // CHECK: %[[WARP_PRED:.+]] = llvm.icmp "eq" {{.*}} : i32
  // CHECK: %[[LEADER_WARP_PRED:.+]] = llvm.and %[[IS_LEADER]], %[[WARP_PRED]] : i1
  // CHECK: %[[ELECT:.+]] = nvvm.elect.sync -> i1
  // CHECK: %[[PRED:.+]] = llvm.and %[[LEADER_WARP_PRED]], %[[ELECT]] : i1
  // CHECK: @$0 cp.async.bulk.tensor.2d.tile::scatter4.global.shared::cta.bulk_group
  // CHECK-SAME: "b,l,r,r,r,r,r,r" %[[PRED]],
  tt.func @tma_scatter_broadcast_two_ctas(%desc: !tt.tensordesc<1x128xbf16, #shared>, %x_offsets: tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, %y_offset: i32, %src: !ttg.memdesc<32x128xbf16, #shared, #ttg.shared_memory, mutable>) {
    ttpg.async_tma_scatter %desc[%x_offsets, %y_offset] %src : !tt.tensordesc<1x128xbf16, #shared>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, i32, !ttg.memdesc<32x128xbf16, #shared, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @atomic_red_relaxed_tensor
  // CHECK: ppu.red.global.gpu.relaxed.add.u32
  // CHECK-NOT: ppu.atom.global
  tt.func @atomic_red_relaxed_tensor(%ptr: tensor<128x!tt.ptr<i32>, #blocked>, %value: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>) {
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %value, %mask : (tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @atomic_red_release_scalar
  // CHECK: ppu.red.global.gpu.release.add.u64
  // CHECK-NOT: ppu.atom.global
  tt.func @atomic_red_release_scalar(%ptr: !tt.ptr<i64>, %value: i64) {
    %old = tt.atomic_rmw add, release, gpu, %ptr, %value : (!tt.ptr<i64>, i64) -> i64
    tt.return
  }

  // CHECK-LABEL: llvm.func @atomic_red_zero
  // CHECK: ppu.red.global.gpu.relaxed.add.u32
  // CHECK-NOT: ppug.load_acquire
  // CHECK-NOT: ppu.atom.global
  tt.func @atomic_red_zero(%ptr: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %zero : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }

  // CHECK-LABEL: llvm.func @atomic_acquire_uses_atom
  // CHECK: ppu.atom.global.gpu.acquire.add.u32
  // CHECK-NOT: ppu.red.global
  tt.func @atomic_acquire_uses_atom(%ptr: !tt.ptr<i32>, %value: i32) {
    %old = tt.atomic_rmw add, acquire, gpu, %ptr, %value : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }

  // CHECK-LABEL: llvm.func @atomic_acq_rel_uses_atom
  // CHECK: ppu.atom.global.gpu.acq_rel.add.u32
  // CHECK-NOT: ppu.red.global
  tt.func @atomic_acq_rel_uses_atom(%ptr: !tt.ptr<i32>, %value: i32) {
    %old = tt.atomic_rmw add, acq_rel, gpu, %ptr, %value : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }

  // CHECK-LABEL: llvm.func @atomic_xchg_uses_atom
  // CHECK: ppu.atom.global.gpu.relaxed.exch.b32
  // CHECK-NOT: ppu.red.global
  tt.func @atomic_xchg_uses_atom(%ptr: !tt.ptr<i32>, %value: i32) {
    %old = tt.atomic_rmw exch, relaxed, gpu, %ptr, %value : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }

  // CHECK-LABEL: llvm.func internal @atomic_used_result_uses_atom
  // CHECK: ppu.atom.global.gpu.relaxed.add.u32
  // CHECK-NOT: ppu.red.global
  tt.func private @atomic_used_result_uses_atom(%ptr: !tt.ptr<i32>, %value: i32) -> i32 {
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %value : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @warpgroup_dot_wait_synchronizes_warpgroups
  tt.func @warpgroup_dot_wait_synchronizes_warpgroups(%arg0: tensor<256xf32, #blocked>) {
    // CHECK: ppug.wgmma_wait_group
    // CHECK-NEXT: nvvm.barrier
    ttpg.warp_group_dot_wait %arg0 {pendings = 0 : i32} : tensor<256xf32, #blocked>
    tt.return
  }

  // CHECK-LABEL: llvm.func @warpgroup_dot_wait_local_does_not_synchronize_warpgroups
  tt.func @warpgroup_dot_wait_local_does_not_synchronize_warpgroups(%arg0: tensor<256xf32, #blocked>) {
    // CHECK: ppug.wgmma_wait_group
    // CHECK-NOT: nvvm.barrier
    // CHECK: llvm.return
    ttpg.warp_group_dot_wait %arg0 {pendings = 0 : i32, warpGroupLocal} : tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#fp4_padded = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, fp4Padded = true}>
#fp4_padded_reduce = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, fp4Padded = true}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @fp4_padded_tma_store_doubles_inner_coordinate
  // CHECK: %[[TWO:.*]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK: %[[INNER:.*]] = llvm.mul %{{.*}}, %[[TWO]] : i32
  // CHECK: cp.async.bulk.tensor.2d.global.shared::cta.bulk_group
  tt.func @fp4_padded_tma_store_doubles_inner_coordinate(%desc: !tt.tensordesc<128x128xi8, #fp4_padded>, %src: !ttg.memdesc<128x128xi8, #fp4_padded, #smem>, %x: i32, %y: i32) {
    ttpg.async_tma_copy_local_to_global %desc[%x, %y] %src : !tt.tensordesc<128x128xi8, #fp4_padded>, !ttg.memdesc<128x128xi8, #fp4_padded, #smem>
    tt.return
  }

  // CHECK-LABEL: llvm.func @fp4_padded_tma_reduce_doubles_inner_coordinate
  // CHECK: %[[TWO:.*]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK: %[[INNER:.*]] = llvm.mul %{{.*}}, %[[TWO]] : i32
  // CHECK: cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group
  tt.func @fp4_padded_tma_reduce_doubles_inner_coordinate(%desc: !tt.tensordesc<128x128xf32, #fp4_padded_reduce>, %src: !ttg.memdesc<128x128xf32, #fp4_padded_reduce, #smem>, %x: i32, %y: i32) {
    ttpg.async_tma_reduce add, %desc[%x, %y] %src : !tt.tensordesc<128x128xf32, #fp4_padded_reduce>, !ttg.memdesc<128x128xf32, #fp4_padded_reduce, #smem>
    tt.return
  }
}

// -----

#blocked_scalar = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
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
    ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %dst, %bar, %pred {multicast} : !tt.tensordesc<64x128xf8E4M3FN, #shared_mc>, !ttg.memdesc<2xi64, #bar_mc, #smem_mc, mutable> -> !ttg.memdesc<64x128xf8E4M3FN, #shared_mc, #smem_mc, mutable>
    ttpg.arrive_barrier %bar, 128 {ppu.cluster_arrive = 2 : i32} : !ttg.memdesc<2xi64, #bar_mc, #smem_mc, mutable>
    tt.return
  }
}
