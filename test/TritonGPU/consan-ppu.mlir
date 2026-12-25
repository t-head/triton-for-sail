// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -tritoninstrument-prepare-consan-captures="target=ppu" -tritoninstrument-concurrency-sanitizer | FileCheck %s

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65536 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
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

#shared_broadcast = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 16 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @ppu_async_copy_broadcast_barrier
  tt.func public @ppu_async_copy_broadcast_barrier() {
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared_broadcast, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared_broadcast, #smem, mutable>
    // CHECK: ttpg.init_barrier
    // CHECK: %[[LEADER_FIXED:.*]] = arith.constant 0 : i32
    // CHECK-NEXT: %[[LEADER_BASE:.*]] = arith.andi %{{.*}}, %[[LEADER_FIXED]] : i32
    // CHECK-NEXT: %[[LEADER_ONE:.*]] = arith.constant 1 : i32
    // CHECK-NEXT: %[[LEADER_CTA:.*]] = arith.shli %[[LEADER_ONE]], %[[LEADER_BASE]] : i32
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state{{.*}}%[[LEADER_CTA]]
    // CHECK: ttpg.async_copy_mbarrier_arrive
    ttpg.async_copy_mbarrier_arrive %bar {noIncrement} : !ttg.memdesc<1xi64, #shared_broadcast, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1], CGALayout = [[0, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @ppu_multicast_tma_per_cta_barrier
  tt.func public @ppu_multicast_tma_per_cta_barrier(
      %desc: !tt.tensordesc<32x32xf32, #shared>,
      %ptr: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    // CHECK: arith.constant 4096 : i64
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: ttpg.barrier_expect
    ttpg.barrier_expect %bar, 4096, %true : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    %cta = tti.experimental_cluster_cta_id : i32
    %non_issuer_cta = arith.cmpi eq, %cta, %c1_i32 : i32
    %mask = tt.splat %non_issuer_cta : i1 -> tensor<32x32xi1, #blocked>
    ttg.async_copy_global_to_local %ptr, %shmem mask %mask : tensor<32x32x!tt.ptr<f32>, #blocked> -> <32x32xf32, #shared, #smem, mutable>
    ttg.async_commit_group
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: %[[ISSUER_MASK:.*]] = arith.constant 1 : i32
    // CHECK: %[[ISSUER_CTA:.*]] = arith.andi %{{.*}}, %[[ISSUER_MASK]] : i32
    // CHECK: %[[ISSUER_ZERO:.*]] = arith.constant 0 : i32
    // CHECK: arith.cmpi eq, %[[ISSUER_CTA]], %[[ISSUER_ZERO]] : i32
    // CHECK: %[[DEST_PATTERN:.*]] = arith.constant 3 : i32
    // CHECK: %[[DEST_RECIPIENTS:.*]] = arith.shli %[[DEST_PATTERN]],
    // CHECK: tt.call @__triton_consan_check_outstanding_commits{{.*}}%[[DEST_RECIPIENTS]]
    // CHECK: %[[BARRIER_PATTERN:.*]] = arith.constant 3 : i32
    // CHECK: %[[BARRIER_RECIPIENTS:.*]] = arith.shli %[[BARRIER_PATTERN]],
    // CHECK: tt.call @__triton_consan_track_barrier_write_for_buffer{{.*}}%[[BARRIER_RECIPIENTS]]
    // CHECK: arith.constant -4096 : i64
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: ttpg.async_tma_copy_global_to_local
    ttpg.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %shmem, %bar, %true {multicast} : !tt.tensordesc<32x32xf32, #shared>, !ttg.memdesc<2xi64, #barrier, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1], CGALayout = [[0, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "ppu:90", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @ppu_multicast_tma_broadcast_barrier
  tt.func public @ppu_multicast_tma_broadcast_barrier(
      %desc: !tt.tensordesc<32x32xf32, #shared>,
      %ptr: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttpg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    // CHECK: arith.constant 4096 : i64
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: ttpg.barrier_expect
    ttpg.barrier_expect %bar, 4096, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %cta = tti.experimental_cluster_cta_id : i32
    %non_issuer_cta = arith.cmpi eq, %cta, %c1_i32 : i32
    %mask = tt.splat %non_issuer_cta : i1 -> tensor<32x32xi1, #blocked>
    ttg.async_copy_global_to_local %ptr, %shmem mask %mask : tensor<32x32x!tt.ptr<f32>, #blocked> -> <32x32xf32, #shared, #smem, mutable>
    ttg.async_commit_group
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: %[[ISSUER_MASK:.*]] = arith.constant 1 : i32
    // CHECK: %[[ISSUER_CTA:.*]] = arith.andi %{{.*}}, %[[ISSUER_MASK]] : i32
    // CHECK: %[[ISSUER_ZERO:.*]] = arith.constant 0 : i32
    // CHECK: arith.cmpi eq, %[[ISSUER_CTA]], %[[ISSUER_ZERO]] : i32
    // CHECK: %[[DEST_PATTERN:.*]] = arith.constant 3 : i32
    // CHECK: %[[DEST_RECIPIENTS:.*]] = arith.shli %[[DEST_PATTERN]],
    // CHECK: tt.call @__triton_consan_check_outstanding_commits{{.*}}%[[DEST_RECIPIENTS]]
    // CHECK: %[[BARRIER_ZERO:.*]] = arith.constant 0 : i32
    // CHECK: %[[BARRIER_BASE:.*]] = arith.andi %{{.*}}, %[[BARRIER_ZERO]] : i32
    // CHECK: %[[BARRIER_PATTERN:.*]] = arith.constant 1 : i32
    // CHECK: %[[BARRIER_RECIPIENTS:.*]] = arith.shli %[[BARRIER_PATTERN]], %[[BARRIER_BASE]] : i32
    // CHECK: tt.call @__triton_consan_track_barrier_write_for_buffer{{.*}}%[[BARRIER_RECIPIENTS]]
    // CHECK: arith.constant -8192 : i64
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: ttpg.async_tma_copy_global_to_local
    ttpg.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %shmem, %bar, %true {multicast} : !tt.tensordesc<32x32xf32, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}
