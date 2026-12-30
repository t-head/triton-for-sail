// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -tritoninstrument-prepare-consan-captures="target=ppu" -tritoninstrument-concurrency-sanitizer | FileCheck %s
// RUN: triton-opt %s -split-input-file -tritongpu-allocate-warp-groups=instrumented=true \
// RUN:   -tritoninstrument-prepare-consan-captures=target=ppu -allocate-shared-memory-ppu=compute-capability=90 \
// RUN:   -convert-triton-gpu-to-llvm-ppu='compute-capability=90 enable-concurrency-sanitizer=true' \
// RUN:   -canonicalize -cse -convert-warp-specialize-to-llvm-ppu \
// RUN:   -canonicalize -cse -symbol-dce -reconcile-unrealized-casts \
// RUN:   | FileCheck %s --check-prefix=LLVM

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65536 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // LLVM-LABEL: llvm.func @ppu_barrier_alloc
  // LLVM: llvm.call @__triton_consan_set_waiting
  // CHECK-LABEL: @ppu_barrier_alloc
  tt.func public @ppu_barrier_alloc() {
    // CHECK: tt.call @__triton_consan_init_barrier_state
    // CHECK: tt.call @__triton_consan_set_waiting
    %c0_i32 = arith.constant 0 : i32
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttpg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @ppu_async_tma_store
  tt.func public @ppu_async_tma_store(%arg0: !tt.tensordesc<32x32xf32, #shared>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    ttpg.async_tma_copy_local_to_global %arg0[%c0_i32, %c0_i32] %0 : !tt.tensordesc<32x32xf32, #shared>, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads
    ttpg.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @ppu_scaled_wgmma_register_scales
  tt.func public @ppu_scaled_wgmma_register_scales(%acc: tensor<64x64xf32, #mma>, %a_scale: tensor<64x1xi8, #blocked>, %b_scale: tensor<64x1xi8, #blocked>) {
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK-NOT: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared, #smem, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x64xf8E4M3FN, #shared, #smem, mutable>
    %dot = ttpg.warp_group_dot_scaled %a scale %a_scale, %b scale %b_scale, %acc, lhs = e4m3 rhs = e4m3 {isAsync = true} : !ttg.memdesc<64x32xf8E4M3FN, #shared, #smem, mutable> * !ttg.memdesc<32x64xf8E4M3FN, #shared, #smem, mutable> -> tensor<64x64xf32, #mma>, tensor<64x1xi8, #blocked>, tensor<64x1xi8, #blocked>
    ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x64xf32, #mma>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 6 : i32} {
  // CHECK-LABEL: tt.func public @ppu_partition_wait
  // CHECK: tt.call @__triton_consan_set_waiting_nw2
  // CHECK: tti.experimental_assert_uniform {{.*}} "Deadlock detected while waiting on an mbarrier"
  // LLVM-LABEL: module attributes {{.*}}"ttg.total-num-warps" = 8 : i32
  // LLVM: llvm.mlir.global internal constant @[[$WAIT_MESSAGE:assertMessage_[0-9]+]]("Deadlock detected while waiting on an mbarrier
  // LLVM: llvm.func @__assertfail(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i64){{$}}
  // LLVM: llvm.func internal @[[$CHECK_WAIT:__triton_consan_check_all_active_waiting_nw2_[A-Za-z0-9_]+_ws]]({{.*}}[[HANDLE:%arg[0-9]+]]: i32) -> i1
  // LLVM-NEXT: [[HELPER_THREADS:%[0-9]+]] = llvm.mlir.constant(64 : i32)
  // LLVM: nvvm.barrier id = [[HANDLE]] number_of_threads = [[HELPER_THREADS]]
  // LLVM-LABEL: llvm.func @ppu_partition_wait
  // LLVM-DAG: [[WORKER:%[0-9]+]] = llvm.mlir.constant(2 : i32)
  // LLVM-DAG: [[THREADS:%[0-9]+]] = llvm.mlir.constant(64 : i32)
  // LLVM-DAG: [[DISPATCH:%[0-9]+]] = llvm.mlir.constant(1 : i32)
  // LLVM-DAG: [[MESSAGE_PTR:%[0-9]+]] = llvm.mlir.addressof @[[$WAIT_MESSAGE]]
  // LLVM: llvm.call_intrinsic "llvm.nvvm.barrier.cta.sync.all"([[DISPATCH]])
  // LLVM: {{.*}}llvm.inline_asm has_side_effects {{.*}}atom.global.acquire.gpu.cas.b32
  // LLVM: llvm.call @__triton_consan_verify_barrier_initialized_nw2_{{.*}}_ws
  // LLVM-NEXT: [[OFFSET_TID:%[0-9]+]] = llvm.sub {{%[0-9]+}}, {{%[0-9]+}} : i32
  // LLVM-NEXT: [[REL_TID:%[0-9]+]] = llvm.and [[OFFSET_TID]], {{%[0-9]+}} : i32
  // LLVM-NEXT: [[NON_LEADER:%[0-9]+]] = llvm.icmp "ne" [[REL_TID]], {{%[0-9]+}} : i32
  // LLVM: [[OK:%[0-9]+]] = llvm.call @[[$CHECK_WAIT]]({{.*}}, [[WORKER]])
  // LLVM-NEXT: nvvm.barrier id = [[WORKER]] number_of_threads = [[THREADS]]
  // LLVM-NEXT: [[ELECT:%[0-9]+]] = nvvm.elect.sync -> i1
  // LLVM-NEXT: [[OWNER:%[0-9]+]] = llvm.and {{%[0-9]+}}, [[ELECT]] : i1
  // LLVM-NEXT: {{.*}}llvm.inline_asm has_side_effects {{.*}}@$3 atom.global.release.gpu.exch.b32{{.*}} [[OWNER]] :
  // LLVM-NEXT: {{%[0-9]+}} = llvm.or [[NON_LEADER]], [[OK]] : i1
  // LLVM: llvm.call @__assertfail([[MESSAGE_PTR]],
  // LLVM: mbarrier.try_wait.parity.shared.b64
  // LLVM: llvm.return
  tt.func public @ppu_partition_wait() {
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%bar) attributes {allocation.offset = 16 : i32, warpGroupStartIds = array<i32: 4>}
    default {
      ttpg.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.warp_yield
    }
    partition0(%worker_bar: !ttg.memdesc<1xi64, #shared, #smem, mutable>) num_warps(2) {
      %phase = arith.constant 0 : i32
      ttpg.wait_barrier %worker_bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1xi64, #shared, #smem, mutable>) -> ()
    tt.return
  }
}
