// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions -cse | FileCheck %s

// Test 1: scf.while where the after-block argument feeds a dot accumulator
// (stays #mma), while the before-block argument is narrowed to #blocked.
// rewriteRegion() must rebuild scf.while when before arguments change layout.

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: [[$BLK:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: [[$MMA:#.*]] = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @while_before_arg_narrowed_after_arg_dot_acc
  // CHECK: %[[W:.*]] = scf.while (%[[B:.*]] = %{{.*}}) : (tensor<16x16xf32, [[$BLK]]>) -> tensor<16x16xf32, [[$MMA]]>
  // CHECK: %[[BCVT:.*]] = ttg.convert_layout %[[B]] : tensor<16x16xf32, [[$BLK]]> -> tensor<16x16xf32, [[$MMA]]>
  // CHECK: scf.condition(%{{.*}}) %[[BCVT]] : tensor<16x16xf32, [[$MMA]]>
  // CHECK: ^bb0(%[[AFTER:.*]]: tensor<16x16xf32, [[$MMA]]>):
  // CHECK: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[AFTER]] : {{.*}} -> tensor<16x16xf32, [[$MMA]]>
  // CHECK: %[[DCVT:.*]] = ttg.convert_layout %[[DOT]] : tensor<16x16xf32, [[$MMA]]> -> tensor<16x16xf32, [[$BLK]]>
  // CHECK: scf.yield %[[DCVT]] : tensor<16x16xf32, [[$BLK]]>
  // CHECK: tt.return %[[W]] : tensor<16x16xf32, [[$MMA]]>
  tt.func public @while_before_arg_narrowed_after_arg_dot_acc(
      %init: tensor<16x16xf32, #blocked>,
      %a: tensor<16x16xf16, #dot_a>,
      %b: tensor<16x16xf16, #dot_b>,
      %cond: i1) -> tensor<16x16xf32, #mma> {
    %init_mma = ttg.convert_layout %init : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
    %res = scf.while (%arg0 = %init_mma) : (tensor<16x16xf32, #mma>) -> tensor<16x16xf32, #mma> {
      scf.condition(%cond) %arg0 : tensor<16x16xf32, #mma>
    } do {
    ^bb0(%acc: tensor<16x16xf32, #mma>):
      %dot = tt.dot %a, %b, %acc : tensor<16x16xf16, #dot_a> * tensor<16x16xf16, #dot_b> -> tensor<16x16xf32, #mma>
      scf.yield %dot : tensor<16x16xf32, #mma>
    }
    tt.return %res : tensor<16x16xf32, #mma>
  }
}

// -----

// Test 2: scf.while where scf.condition supplies #mma and scf.yield supplies
// #blocked. The while result and tied after-block argument must stay
// synchronized (#mma) while the before-block argument narrows to #blocked.

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: [[$BLK:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: [[$MMA:#.*]] = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @while_condition_yield_different_layouts
  // CHECK: %[[W:.*]] = scf.while (%{{.*}} = %{{.*}}) : (tensor<16x16xf32, [[$BLK]]>) -> tensor<16x16xf32, [[$MMA]]>
  // CHECK: scf.condition(%{{.*}}) %{{.*}} : tensor<16x16xf32, [[$MMA]]>
  // CHECK: ^bb0(%{{.*}}: tensor<16x16xf32, [[$MMA]]>):
  // CHECK: scf.yield %{{.*}} : tensor<16x16xf32, [[$BLK]]>
  // CHECK: tt.return %[[W]] : tensor<16x16xf32, [[$MMA]]>
  tt.func public @while_condition_yield_different_layouts(
      %cond_val: tensor<16x16xf32, #mma>,
      %yield_val: tensor<16x16xf32, #blocked>,
      %cond: i1) -> tensor<16x16xf32, #mma> {
    %yield_mma = ttg.convert_layout %yield_val : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
    %res = scf.while (%arg0 = %yield_mma) : (tensor<16x16xf32, #mma>) -> tensor<16x16xf32, #mma> {
      scf.condition(%cond) %cond_val : tensor<16x16xf32, #mma>
    } do {
    ^bb0(%after: tensor<16x16xf32, #mma>):
      %sum = arith.addf %after, %after : tensor<16x16xf32, #mma>
      %sum_cvt = ttg.convert_layout %sum : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
      %next = arith.addf %sum_cvt, %yield_val : tensor<16x16xf32, #blocked>
      %next_mma = ttg.convert_layout %next : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
      scf.yield %next_mma : tensor<16x16xf32, #mma>
    }
    tt.return %res : tensor<16x16xf32, #mma>
  }
}

// -----

// Test 3: Multi-result same-encoding op (tt.elementwise_inline_asm) where only
// result #1 feeds a dot accumulator. Both results must share the accumulator
// exemption and resolve to #mma without use-after-erase.

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: [[$MMA:#.*]] = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @multi_result_inline_asm_one_dot_acc
  // CHECK: %[[ASM:.*]]:2 = tt.elementwise_inline_asm {{.*}} -> tensor<16x16xf32, [[$MMA]]>, tensor<16x16xf32, [[$MMA]]>
  // CHECK: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[ASM]]#1 : {{.*}} -> tensor<16x16xf32, [[$MMA]]>
  // CHECK: tt.return %[[ASM]]#0, %[[DOT]] : tensor<16x16xf32, [[$MMA]]>, tensor<16x16xf32, [[$MMA]]>
  tt.func public @multi_result_inline_asm_one_dot_acc(
      %x: tensor<16x16xf32, #blocked>,
      %y: tensor<16x16xf32, #mma>,
      %a: tensor<16x16xf16, #dot_a>,
      %b: tensor<16x16xf16, #dot_b>) -> (tensor<16x16xf32, #mma>, tensor<16x16xf32, #mma>) {
    %x_mma = ttg.convert_layout %x : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
    %asm:2 = tt.elementwise_inline_asm "mov.b32 $0, $2; mov.b32 $1, $3;"
      {constraints = "=r,=r,r,r", packed_element = 1 : i32, pure = true}
      %x_mma, %y : tensor<16x16xf32, #mma>, tensor<16x16xf32, #mma>
      -> tensor<16x16xf32, #mma>, tensor<16x16xf32, #mma>
    %dot = tt.dot %a, %b, %asm#1 : tensor<16x16xf16, #dot_a> * tensor<16x16xf16, #dot_b> -> tensor<16x16xf32, #mma>
    tt.return %asm#0, %dot : tensor<16x16xf32, #mma>, tensor<16x16xf32, #mma>
  }
}

// -----

// Test 4: Multi-result tt.scan with two non-MMA blocked candidates (different
// warp duplication) where only result #1 feeds a dot accumulator. Both results
// must stay in #blocked_dup so they share one encoding and avoid extra dot
// accumulator conversions.

#blocked_dup = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_dist = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #blocked_dup}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #blocked_dup}>

// CHECK-DAG: [[$BLK_DUP:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @multi_result_scan_one_dot_acc
  // CHECK: %[[SCAN:.*]]:2 = "tt.scan"({{.*}}) <{axis = 0 : i32, reverse = false}>
  // CHECK: -> (tensor<16x16xf32, [[$BLK_DUP]]>, tensor<16x16xf32, [[$BLK_DUP]]>)
  // CHECK: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[SCAN]]#1 : {{.*}} -> tensor<16x16xf32, [[$BLK_DUP]]>
  // CHECK: tt.return %[[SCAN]]#0, %[[DOT]] : tensor<16x16xf32, [[$BLK_DUP]]>, tensor<16x16xf32, [[$BLK_DUP]]>
  tt.func public @multi_result_scan_one_dot_acc(
      %y: tensor<16x16xf32, #blocked_dist>,
      %x: tensor<16x16xf32, #blocked_dup>,
      %a: tensor<16x16xf16, #dot_a>,
      %b: tensor<16x16xf16, #dot_b>) -> (tensor<16x16xf32, #blocked_dup>, tensor<16x16xf32, #blocked_dup>) {
    %y_dup = ttg.convert_layout %y : tensor<16x16xf32, #blocked_dist> -> tensor<16x16xf32, #blocked_dup>
    %s:2 = "tt.scan"(%x, %y_dup) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: f32, %a1: f32, %b0: f32, %b1: f32):
      %r0 = arith.addf %a0, %b0 : f32
      %r1 = arith.addf %a1, %b1 : f32
      tt.scan.return %r0, %r1 : f32, f32
    }) : (tensor<16x16xf32, #blocked_dup>, tensor<16x16xf32, #blocked_dup>)
       -> (tensor<16x16xf32, #blocked_dup>, tensor<16x16xf32, #blocked_dup>)
    %dot = tt.dot %a, %b, %s#1 : tensor<16x16xf16, #dot_a> * tensor<16x16xf16, #dot_b> -> tensor<16x16xf32, #blocked_dup>
    tt.return %s#0, %dot : tensor<16x16xf32, #blocked_dup>, tensor<16x16xf32, #blocked_dup>
  }
}

// -----

// Test 5: Multi-result warp_group_dot_wait (both ttng and ttpg) where result #0
// narrows to #blocked while result #1 stays #mma. Each tied operand/result pair
// must be rewritten with its own selected encoding.

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: [[$BLK:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: [[$MMA:#.*]] = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @multi_result_ttng_warp_group_dot_wait_mixed
  // CHECK: %[[W:.*]]:2 = ttng.warp_group_dot_wait %{{.*}}, %{{.*}} {pendings = 0 : i32} : tensor<16x16xf32, [[$BLK]]>, tensor<64x16xf32, [[$MMA]]>
  // CHECK: tt.return %[[W]]#0, %[[W]]#1 : tensor<16x16xf32, [[$BLK]]>, tensor<64x16xf32, [[$MMA]]>
  tt.func public @multi_result_ttng_warp_group_dot_wait_mixed(
      %small_blk: tensor<16x16xf32, #blocked>,
      %small_mma: tensor<16x16xf32, #mma>,
      %large_blk: tensor<64x16xf32, #blocked>,
      %large_mma: tensor<64x16xf32, #mma>) -> (tensor<16x16xf32, #blocked>, tensor<64x16xf32, #mma>) {
    %s_cvt = ttg.convert_layout %small_blk : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
    %s_sum = arith.addf %s_cvt, %small_mma : tensor<16x16xf32, #mma>
    %l_cvt = ttg.convert_layout %large_blk : tensor<64x16xf32, #blocked> -> tensor<64x16xf32, #mma>
    %l_sum = arith.addf %l_cvt, %large_mma : tensor<64x16xf32, #mma>
    %w:2 = ttng.warp_group_dot_wait %s_sum, %l_sum {pendings = 0 : i32}
      : tensor<16x16xf32, #mma>, tensor<64x16xf32, #mma>
    %w0_blk = ttg.convert_layout %w#0 : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
    tt.return %w0_blk, %w#1 : tensor<16x16xf32, #blocked>, tensor<64x16xf32, #mma>
  }

  // CHECK-LABEL: tt.func public @multi_result_ttpg_warp_group_dot_wait_mixed
  // CHECK: %[[PW:.*]]:2 = ttpg.warp_group_dot_wait %{{.*}}, %{{.*}} {pendings = 0 : i32} : tensor<16x16xf32, [[$BLK]]>, tensor<64x16xf32, [[$MMA]]>
  // CHECK: tt.return %[[PW]]#0, %[[PW]]#1 : tensor<16x16xf32, [[$BLK]]>, tensor<64x16xf32, [[$MMA]]>
  tt.func public @multi_result_ttpg_warp_group_dot_wait_mixed(
      %small_blk: tensor<16x16xf32, #blocked>,
      %small_mma: tensor<16x16xf32, #mma>,
      %large_blk: tensor<64x16xf32, #blocked>,
      %large_mma: tensor<64x16xf32, #mma>) -> (tensor<16x16xf32, #blocked>, tensor<64x16xf32, #mma>) {
    %s_cvt = ttg.convert_layout %small_blk : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
    %s_sum = arith.addf %s_cvt, %small_mma : tensor<16x16xf32, #mma>
    %l_cvt = ttg.convert_layout %large_blk : tensor<64x16xf32, #blocked> -> tensor<64x16xf32, #mma>
    %l_sum = arith.addf %l_cvt, %large_mma : tensor<64x16xf32, #mma>
    %w:2 = ttpg.warp_group_dot_wait %s_sum, %l_sum {pendings = 0 : i32}
      : tensor<16x16xf32, #mma>, tensor<64x16xf32, #mma>
    %w0_blk = ttg.convert_layout %w#0 : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
    tt.return %w0_blk, %w#1 : tensor<16x16xf32, #blocked>, tensor<64x16xf32, #mma>
  }
}

// -----

// Test 6: Phase 2 dot-accumulator exemption when the dot accumulator has
// non-MMA candidates (#blocked_acc, #blocked_dist, #blocked_dup) and an operand
// narrowed in Phase 1 to #blocked_dist. Phase 2 must skip the dot accumulator
// so it stays in #blocked_acc without inserting an extra accumulator conversion.

#blocked_dup = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_acc = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_dist = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #blocked_acc}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #blocked_acc}>

// CHECK-DAG: [[$BLK_ACC:#.*]] = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @phase2_dot_acc_non_mma_tie_exempt
  // CHECK: %[[PRE:.*]] = arith.addf %{{.*}}, %{{.*}} : tensor<16x16xf32, [[$BLK_ACC]]>
  // CHECK: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[PRE]] : {{.*}} -> tensor<16x16xf32, [[$BLK_ACC]]>
  // CHECK: tt.return %[[DOT]] : tensor<16x16xf32, [[$BLK_ACC]]>
  tt.func public @phase2_dot_acc_non_mma_tie_exempt(
      %dup_arg: tensor<16x16xf32, #blocked_dup>,
      %dist_arg: tensor<16x16xf32, #blocked_dist>,
      %a: tensor<16x16xf16, #dot_a>,
      %b: tensor<16x16xf16, #dot_b>,
      %acc_init: tensor<16x16xf32, #blocked_acc>) -> tensor<16x16xf32, #blocked_acc> {
    %dist_dup = ttg.convert_layout %dist_arg : tensor<16x16xf32, #blocked_dist> -> tensor<16x16xf32, #blocked_dup>
    %narrowed = arith.mulf %dup_arg, %dist_dup : tensor<16x16xf32, #blocked_dup>
    %narrowed_acc = ttg.convert_layout %narrowed : tensor<16x16xf32, #blocked_dup> -> tensor<16x16xf32, #blocked_acc>
    %pre_dot = arith.addf %acc_init, %narrowed_acc : tensor<16x16xf32, #blocked_acc>
    %dot = tt.dot %a, %b, %pre_dot : tensor<16x16xf16, #dot_a> * tensor<16x16xf16, #dot_b> -> tensor<16x16xf32, #blocked_acc>
    tt.return %dot : tensor<16x16xf32, #blocked_acc>
  }
}

// -----

// Test 7: Phase 2 singleton provenance propagation through tt.expand_dims and
// tt.broadcast so a downstream non-MMA tie prefers the narrowed producer's
// layout instead of falling back to insertion order.

#blocked_dist = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_other = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1d_dup = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#slice1_dist = #ttg.slice<{dim = 1, parent = #blocked_dist}>

// CHECK-DAG: [[$BLK_DIST:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @phase2_singleton_provenance_expand_broadcast
  // CHECK: %[[EXP:.*]] = tt.expand_dims %{{.*}} {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = [[$BLK_DIST]]}>> -> tensor<16x1xf32, [[$BLK_DIST]]>
  // CHECK: %[[BC:.*]] = tt.broadcast %[[EXP]] : tensor<16x1xf32, [[$BLK_DIST]]> -> tensor<16x16xf32, [[$BLK_DIST]]>
  // CHECK: %[[SUM:.*]] = arith.addf %{{.*}}, %[[BC]] : tensor<16x16xf32, [[$BLK_DIST]]>
  // CHECK: tt.return %[[SUM]] : tensor<16x16xf32, [[$BLK_DIST]]>
  tt.func public @phase2_singleton_provenance_expand_broadcast(
      %v_dup: tensor<16xf32, #blocked1d_dup>,
      %v_slice: tensor<16xf32, #slice1_dist>,
      %other: tensor<16x16xf32, #blocked_other>) -> tensor<16x16xf32, #blocked_dist> {
    %v_cvt = ttg.convert_layout %v_dup : tensor<16xf32, #blocked1d_dup> -> tensor<16xf32, #slice1_dist>
    %v = arith.addf %v_cvt, %v_slice : tensor<16xf32, #slice1_dist>
    %exp = tt.expand_dims %v {axis = 1 : i32} : tensor<16xf32, #slice1_dist> -> tensor<16x1xf32, #blocked_dist>
    %bcast = tt.broadcast %exp : tensor<16x1xf32, #blocked_dist> -> tensor<16x16xf32, #blocked_dist>
    %other_cvt = ttg.convert_layout %other : tensor<16x16xf32, #blocked_other> -> tensor<16x16xf32, #blocked_dist>
    %sum = arith.addf %other_cvt, %bcast : tensor<16x16xf32, #blocked_dist>
    tt.return %sum : tensor<16x16xf32, #blocked_dist>
  }
}

// -----

// Test 8: Phase 2 frozen-snapshot wave order independence.
// For add(x, seedB) where x depends on seedA (distance 1) and seedB is already
// resolved in Wave 1, add must pick seedB's layout (#blocked_b) in Wave 1
// rather than seeing x's in-place update to #blocked_a.

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_b = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_c = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

// CHECK-DAG: [[$BLK_A:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: [[$BLK_B:#.*]] = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @phase2_frozen_snapshot_order_independence
  // CHECK: %[[X:.*]] = arith.subf %{{.*}}, %{{.*}} : tensor<16x16xf32, [[$BLK_A]]>
  // CHECK: %[[ADD:.*]] = arith.addf %{{.*}}, %{{.*}} : tensor<16x16xf32, [[$BLK_B]]>
  // CHECK: tt.return %[[X]], %[[ADD]] : tensor<16x16xf32, [[$BLK_A]]>, tensor<16x16xf32, [[$BLK_B]]>
  tt.func public @phase2_frozen_snapshot_order_independence(
      %a: tensor<16x16xf32, #blocked_a>,
      %b: tensor<16x16xf32, #blocked_b>,
      %c: tensor<16x16xf32, #blocked_c>,
      %m0: tensor<16x16xf32, #mma>,
      %m1: tensor<16x16xf32, #mma>) -> (tensor<16x16xf32, #blocked_a>, tensor<16x16xf32, #blocked_b>) {
    %a_mma = ttg.convert_layout %a : tensor<16x16xf32, #blocked_a> -> tensor<16x16xf32, #mma>
    %seed_a = arith.mulf %a_mma, %m0 : tensor<16x16xf32, #mma>
    %b_mma = ttg.convert_layout %b : tensor<16x16xf32, #blocked_b> -> tensor<16x16xf32, #mma>
    %seed_b = arith.mulf %b_mma, %m1 : tensor<16x16xf32, #mma>
    %sa_c = ttg.convert_layout %seed_a : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked_c>
    %x = arith.subf %sa_c, %c : tensor<16x16xf32, #blocked_c>
    %sb_c = ttg.convert_layout %seed_b : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked_c>
    %add = arith.addf %x, %sb_c : tensor<16x16xf32, #blocked_c>
    %x_a = ttg.convert_layout %x : tensor<16x16xf32, #blocked_c> -> tensor<16x16xf32, #blocked_a>
    %add_b = ttg.convert_layout %add : tensor<16x16xf32, #blocked_c> -> tensor<16x16xf32, #blocked_b>
    tt.return %x_a, %add_b : tensor<16x16xf32, #blocked_a>, tensor<16x16xf32, #blocked_b>
  }
}
