// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -tritongpu-test-pipeline-lower-loop | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @aiu_late_reader_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: async_aiu_copy_global_to_local
  // CHECK: ttg.async_wait
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: %[[READ:.*]] = ttg.local_load %[[ALLOC]]
  // CHECK: "use"(%[[READ]])
  tt.func @aiu_late_reader_keeps_snapshot(%ptr: !tt.ptr<f16>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    scf.for %i = %zero to %end step %one : i32 {
      %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>, loop.stage = 0 : i32, loop.cluster = 2 : i32} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x32xf16, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %read = ttg.local_load %alloc {loop.stage = 2 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%read) {loop.stage = 2 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @aiu_same_stage_reader_forwards
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK-NOT: ttg.local_alloc
  // CHECK: async_aiu_copy_global_to_local
  // CHECK: %[[WAIT:.*]] = ttg.async_wait
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_index
  // CHECK-NOT: ttg.local_alloc
  // CHECK: %[[READ:.*]] = ttg.local_load %[[VIEW]] token %[[WAIT]]
  // CHECK: "use"(%[[READ]])
  // CHECK-NOT: ttg.local_alloc
  // CHECK: tt.return
  tt.func @aiu_same_stage_reader_forwards(%ptr: !tt.ptr<f16>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    scf.for %i = %zero to %end step %one : i32 {
      %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>, loop.stage = 0 : i32, loop.cluster = 1 : i32} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x32xf16, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %read = ttg.local_load %alloc {loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%read) {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 1 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @aiu_equal_type_late_reader_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: ttg.local_load %[[ALLOC]]
  tt.func @aiu_equal_type_late_reader_keeps_snapshot(%ptr: !tt.ptr<f16>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    scf.for %i = %zero to %end step %one : i32 {
      %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>, loop.stage = 0 : i32, loop.cluster = 2 : i32} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x32xf16, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>
      %read = ttg.local_load %alloc {loop.stage = 2 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> tensor<16x32xf16, #blocked>
      "use"(%read) {loop.stage = 2 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @aiu_reuse_boundary_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x16x32xf16
  // CHECK: scf.for
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: ttg.local_load %[[ALLOC]]
  tt.func @aiu_reuse_boundary_keeps_snapshot(%ptr: !tt.ptr<f16>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    scf.for %i = %zero to %end step %one : i32 {
      %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>, loop.stage = 0 : i32, loop.cluster = 0 : i32} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x32xf16, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 2 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %read = ttg.local_load %alloc {loop.stage = 2 : i32, loop.cluster = 1 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%read) {loop.stage = 2 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @aiu_mixed_readers_keep_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: ttg.local_load %[[ALLOC]]
  // CHECK: ttg.local_load %[[ALLOC]]
  tt.func @aiu_mixed_readers_keep_snapshot(%ptr: !tt.ptr<f16>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    scf.for %i = %zero to %end step %one : i32 {
      %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>, loop.stage = 0 : i32, loop.cluster = 2 : i32} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x32xf16, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %early = ttg.local_load %alloc {loop.stage = 1 : i32, loop.cluster = 1 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%early) {loop.stage = 1 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> ()
      %late = ttg.local_load %alloc {loop.stage = 2 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%late) {loop.stage = 2 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @async_copy_late_reader_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: ttg.async_copy_global_to_local
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: ttg.local_load %[[ALLOC]]
  tt.func @async_copy_late_reader_keeps_snapshot(%ptrs: tensor<16x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>}, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %i = %zero to %end step %one : i32 {
      %value = tt.load %ptrs {loop.stage = 0 : i32, loop.cluster = 2 : i32} : tensor<16x32x!tt.ptr<f16>, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %read = ttg.local_load %alloc {loop.stage = 2 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%read) {loop.stage = 2 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#trans = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @async_copy_transpose_chain_forwards
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK-NOT: ttg.local_alloc
  // CHECK: ttg.async_copy_global_to_local
  // CHECK: %[[WAIT:.*]] = ttg.async_wait
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_index
  // CHECK-NOT: ttg.local_alloc
  // CHECK: %[[TRANS:.*]] = ttg.memdesc_trans %[[VIEW]]
  // CHECK-SAME: -> !ttg.memdesc<32x16xf16, #{{.*}}, #smem, mutable>
  // CHECK: %[[BACK:.*]] = ttg.memdesc_trans %[[TRANS]]
  // CHECK: %[[READ:.*]] = ttg.local_load %[[BACK]] token %[[WAIT]]
  // CHECK: "use"(%[[READ]])
  // CHECK-NOT: ttg.local_alloc
  // CHECK: tt.return
  tt.func @async_copy_transpose_chain_forwards(%ptrs: tensor<16x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>}, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %i = %zero to %end step %one : i32 {
      %value = tt.load %ptrs {loop.stage = 0 : i32, loop.cluster = 1 : i32} : tensor<16x32x!tt.ptr<f16>, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %trans = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>, loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> !ttg.memdesc<32x16xf16, #trans, #smem>
      %back = ttg.memdesc_trans %trans {order = array<i32: 1, 0>, loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<32x16xf16, #trans, #smem> -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %read = ttg.local_load %back {loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #blocked>
      "use"(%read) {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 1 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#trans = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @aiu_transpose_late_reader_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: %[[TRANS:.*]] = ttg.memdesc_trans %[[ALLOC]]
  // CHECK: ttg.local_load %[[TRANS]]
  tt.func @aiu_transpose_late_reader_keeps_snapshot(%ptr: !tt.ptr<f16>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %rows = arith.constant 16 : i64
    %cols = arith.constant 32 : i64
    %stride_one = arith.constant 1 : i64
    scf.for %i = %zero to %end step %one : i32 {
      %value = "tt.aiu_load"(%ptr, %zero, %zero, %rows, %cols, %cols, %stride_one) {order = array<i32: 1, 0>, loop.stage = 0 : i32, loop.cluster = 2 : i32} : (!tt.ptr<f16>, i32, i32, i64, i64, i64, i64) -> tensor<16x32xf16, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 1 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %trans = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>, loop.stage = 1 : i32, loop.cluster = 1 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> !ttg.memdesc<32x16xf16, #trans, #smem>
      %read = ttg.local_load %trans {loop.stage = 2 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<32x16xf16, #trans, #smem> -> tensor<32x16xf16, #blocked>
      "use"(%read) {loop.stage = 2 : i32, loop.cluster = 0 : i32} : (tensor<32x16xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#trans = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @async_copy_transpose_escape_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: %[[TRANS:.*]] = ttg.memdesc_trans %[[ALLOC]]
  // CHECK: "escape"(%[[TRANS]])
  tt.func @async_copy_transpose_escape_keeps_snapshot(%ptrs: tensor<16x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>}, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %i = %zero to %end step %one : i32 {
      %value = tt.load %ptrs {loop.stage = 0 : i32, loop.cluster = 1 : i32} : tensor<16x32x!tt.ptr<f16>, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %trans = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>, loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem> -> !ttg.memdesc<32x16xf16, #trans, #smem>
      %read = ttg.local_load %trans {loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<32x16xf16, #trans, #smem> -> tensor<32x16xf16, #blocked>
      "escape"(%trans) {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (!ttg.memdesc<32x16xf16, #trans, #smem>) -> ()
      "use"(%read) {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<32x16xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 1 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#trans = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  // CHECK-LABEL: @async_copy_transpose_write_keeps_snapshot
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16
  // CHECK: scf.for
  // CHECK: %[[SNAPSHOT:.*]] = ttg.local_load
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc %[[SNAPSHOT]]
  // CHECK: %[[TRANS:.*]] = ttg.memdesc_trans %[[ALLOC]]
  // CHECK: ttg.local_store %{{.*}}, %[[TRANS]]
  // CHECK: ttg.local_load %[[TRANS]]
  tt.func @async_copy_transpose_write_keeps_snapshot(%ptrs: tensor<16x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>}, %replacement: tensor<32x16xf16, #blocked>, %end: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %i = %zero to %end step %one : i32 {
      %value = tt.load %ptrs {loop.stage = 0 : i32, loop.cluster = 1 : i32} : tensor<16x32x!tt.ptr<f16>, #blocked>
      %alloc = ttg.local_alloc %value {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>
      %trans = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>, loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x16xf16, #trans, #smem, mutable>
      ttg.local_store %replacement, %trans {loop.stage = 1 : i32, loop.cluster = 0 : i32} : tensor<32x16xf16, #blocked> -> !ttg.memdesc<32x16xf16, #trans, #smem, mutable>
      %read = ttg.local_load %trans {loop.stage = 1 : i32, loop.cluster = 0 : i32} : !ttg.memdesc<32x16xf16, #trans, #smem, mutable> -> tensor<32x16xf16, #blocked>
      "use"(%read) {loop.stage = 1 : i32, loop.cluster = 0 : i32} : (tensor<32x16xf16, #blocked>) -> ()
    } {tt.scheduled_max_stage = 1 : i32}
    tt.return
  }
}
