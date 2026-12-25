// RUN: triton-opt %s -split-input-file --triton-ppu-gpu-hoist-mbarrier-lifecycle | FileCheck %s

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @hoist_loop_lifecycle
  // CHECK: %[[BAR:.*]] = ttg.local_alloc : () -> !ttg.memdesc<1xi64,
  // CHECK-NEXT: ttpg.init_barrier %[[BAR]], 1
  // CHECK: scf.for {{.*}} iter_args(%[[PHASE:.*]] = %{{.*}}) -> (i32)
  // CHECK: ttpg.async_tma_copy_global_to_local {{.*}} %[[BAR]], %true
  // CHECK: ttpg.wait_barrier %[[BAR]], %[[PHASE]]
  // CHECK-NEXT: %[[NEXT:.*]] = arith.xori %[[PHASE]],
  // CHECK: scf.yield %[[NEXT]]
  // CHECK: ttpg.inval_barrier %[[BAR]]
  // CHECK-NEXT: tt.return
  tt.func @hoist_loop_lifecycle(%desc: !tt.tensordesc<64x128xf16, #nvmma>) {
    %c0 = arith.constant 0 : i32
    %i0 = arith.constant 0 : index
    %i4 = arith.constant 4 : index
    %i1 = arith.constant 1 : index
    %true = arith.constant true
    scf.for %i = %i0 to %i4 step %i1 {
      %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
      %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.barrier_expect %bar, 16384, %true : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true :
        !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
      ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.inval_barrier %bar : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    }
    tt.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @skip_no_loop_sequential_lifecycle
  // CHECK: ttpg.init_barrier
  // CHECK: ttpg.wait_barrier
  // CHECK-NEXT: ttpg.inval_barrier
  // CHECK-NEXT: ttpg.init_barrier
  // CHECK: ttpg.wait_barrier
  // CHECK-NEXT: ttpg.inval_barrier
  // CHECK-NEXT: tt.return
  tt.func @skip_no_loop_sequential_lifecycle(%desc: !tt.tensordesc<64x128xf16, #nvmma>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.barrier_expect %bar, 16384, %true : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.inval_barrier %bar : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.barrier_expect %bar, 16384, %true : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttpg.inval_barrier %bar : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    tt.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @hoist_multicast_loop_lifecycle
  // CHECK: %[[BAR:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2xi64,
  // CHECK-NEXT: ttpg.init_barrier %[[BAR]], 1
  // CHECK: scf.for {{.*}} iter_args(%[[PHASE:.*]] = %{{.*}}) -> (i32)
  // CHECK: ttpg.async_tma_copy_global_to_local {{.*}} %[[BAR]], %true {multicast}
  // CHECK: ttpg.wait_barrier %[[BAR]], %[[PHASE]]
  // CHECK-NEXT: %[[NEXT:.*]] = arith.xori %[[PHASE]],
  // CHECK: scf.yield %[[NEXT]]
  // CHECK: ttpg.inval_barrier %[[BAR]]
  // CHECK-NEXT: tt.return
  tt.func @hoist_multicast_loop_lifecycle(%desc: !tt.tensordesc<64x128xf16, #nvmma>) {
    %c0 = arith.constant 0 : i32
    %i0 = arith.constant 0 : index
    %i4 = arith.constant 4 : index
    %i1 = arith.constant 1 : index
    %true = arith.constant true
    scf.for %i = %i0 to %i4 step %i1 {
      %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
      %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
      ttpg.init_barrier %bar, 1 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
      ttpg.barrier_expect %bar, 16384, %true : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
      ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true {multicast} :
        !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
      ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
      ttpg.inval_barrier %bar : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    }
    tt.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @skip_loop_lifecycle_with_multiple_waits
  // CHECK: scf.for
  // CHECK-NOT: iter_args
  // CHECK: %[[BAR:.*]] = ttg.local_alloc : () -> !ttg.memdesc<1xi64,
  // CHECK-NEXT: ttpg.init_barrier %[[BAR]], 1
  // CHECK: ttpg.wait_barrier %[[BAR]], %[[ZERO:.*]]
  // CHECK-NEXT: ttpg.wait_barrier %[[BAR]], %[[ZERO]]
  // CHECK-NEXT: ttpg.inval_barrier %[[BAR]]
  // CHECK-NOT: arith.xori
  // CHECK: tt.return
  tt.func @skip_loop_lifecycle_with_multiple_waits(%desc: !tt.tensordesc<64x128xf16, #nvmma>) {
    %c0 = arith.constant 0 : i32
    %i0 = arith.constant 0 : index
    %i4 = arith.constant 4 : index
    %i1 = arith.constant 1 : index
    %true = arith.constant true
    scf.for %i = %i0 to %i4 step %i1 {
      %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
      %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.barrier_expect %bar, 16384, %true : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true :
        !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
      ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
      ttpg.inval_barrier %bar : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    }
    tt.return
  }
}
