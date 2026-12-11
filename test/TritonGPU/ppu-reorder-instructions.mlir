// RUN: triton-opt %s -split-input-file -tritonppugpu-reorder-instructions | FileCheck %s --enable-var-scope

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#mma4 = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#a4 = #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 2}>
#b4 = #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @sink_a_and_b
  // CHECK: scf.for
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-SAME: opIdx = 0
  // CHECK-NEXT: %[[B:.*]] = ttg.local_load %arg1
  // CHECK-SAME: opIdx = 1
  // CHECK-NEXT: %[[SECOND:.*]] = tt.dot %[[A]], %[[B]], %[[FIRST]]
  // CHECK-NEXT: scf.yield %[[SECOND]]
  tt.func private @sink_a_and_b(%amem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %bmem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %amem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %b1 = ttg.local_load %bmem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #b>
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b1, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @hoist_a_and_b
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-SAME: opIdx = 0
  // CHECK-NEXT: %[[B:.*]] = ttg.local_load %arg1
  // CHECK-SAME: opIdx = 1
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: tt.dot %[[A]], %[[B]], %[[ACC]]
  tt.func private @hoist_a_and_b(%amem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %bmem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %a1 = ttg.local_load %amem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %b1 = ttg.local_load %bmem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #b>
      %d1 = tt.dot %a1, %b1, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @hoist_pure_view_dependency
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[VIEW:.*]] = ttg.memdesc_subslice
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[VIEW]]
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @hoist_pure_view_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %view = ttg.memdesc_subslice %mem[0, 0] : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      %a1 = ttg.local_load %view : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_multiuse_reader
  // CHECK: scf.for
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot %[[A]],
  // CHECK-NEXT: tt.dot %[[A]], %arg1, %[[FIRST]]
  tt.func private @keep_multiuse_reader(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d0 = tt.dot %a1, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_before_barrier
  // CHECK: scf.for
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_before_barrier(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      ttg.barrier local
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_before_alias_write
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %arg0
  // CHECK: scf.for
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: ttg.local_store %arg1, %[[VIEW]]
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_before_alias_write(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %view = ttg.memdesc_subslice %mem[0, 0] : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      ttg.local_store %a0, %view : tensor<16x16xf16, #a> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_after_wait
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: ttg.async_wait
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_wait(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      ttg.async_wait {num = 0 : i32}
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_wait_dependency
  // CHECK: tt.dot
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: %[[WAIT:.*]] = ttg.async_wait
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0 token %[[WAIT]]
  // CHECK-NEXT: tt.dot %[[A]],
  tt.func private @keep_wait_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %wait = ttg.async_wait {num = 0 : i32}
      %a1 = ttg.local_load %mem token %wait : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_allocation_dependency
  // CHECK: tt.dot
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: %[[MEM:.*]] = ttg.local_alloc
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[MEM]]
  // CHECK-NEXT: tt.dot %[[A]],
  tt.func private @keep_allocation_dependency(%a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %mem = ttg.local_alloc %a0 : (tensor<16x16xf16, #a>) -> !ttg.memdesc<16x16xf16, #linear, #smem>
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_multiuse_dependency
  // CHECK: tt.dot
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: %[[VIEW:.*]] = ttg.memdesc_subslice
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[VIEW]]
  // CHECK-NEXT: ttg.local_load %[[VIEW]]
  // CHECK-NEXT: tt.dot %[[A]],
  tt.func private @keep_multiuse_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %view = ttg.memdesc_subslice %mem[0, 0] : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      %a1 = ttg.local_load %view : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %other = ttg.local_load %view : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #blocked>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  tt.func private @unknown_effects()

  // CHECK-LABEL: @keep_after_unknown_effects
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.call @unknown_effects()
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_unknown_effects(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      tt.call @unknown_effects() : () -> ()
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_across_nested_loop
  // CHECK: scf.for
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: scf.for
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_across_nested_loop(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      scf.for %j = %lb to %ub step %step : i32 {
        scf.yield
      }
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // Pure combiners do not prevent a reader from crossing reduce and scan.
  // CHECK-LABEL: @hoist_across_reduce_and_scan
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: %[[ROWS:.*]] = "tt.reduce"
  // CHECK: tt.reduce.return
  // CHECK-NEXT: })
  // CHECK-NEXT: %[[SCAN:.*]] = "tt.scan"(%[[ROWS]])
  // CHECK: tt.scan.return
  // CHECK-NEXT: })
  // CHECK-NEXT: %[[EXPANDED:.*]] = tt.expand_dims %[[SCAN]]
  // CHECK-NEXT: %[[BROADCAST:.*]] = tt.broadcast %[[EXPANDED]]
  // CHECK-NEXT: %[[CONVERTED:.*]] = ttg.convert_layout %[[BROADCAST]]
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[CONVERTED]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @hoist_across_reduce_and_scan(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %values: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %rows = "tt.reduce"(%values) <{axis = 1 : i32}> ({
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        tt.reduce.return %sum : f32
      }) : (tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %scan = "tt.scan"(%rows) <{axis = 0 : i32, reverse = false}> ({
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        tt.scan.return %sum : f32
      }) : (tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %expanded = tt.expand_dims %scan {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
      %broadcast = tt.broadcast %expanded : tensor<16x1xf32, #blocked> -> tensor<16x16xf32, #blocked>
      %converted = ttg.convert_layout %broadcast : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %converted : tensor<16x16xf32, #mma>
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @hoist_across_pure_if
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: %[[ACC:.*]] = scf.if %arg7
  // CHECK-NEXT: %[[SUM:.*]] = arith.addf %[[FIRST]],
  // CHECK-NEXT: scf.yield %[[SUM]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: %[[NEG:.*]] = arith.negf %[[FIRST]]
  // CHECK-NEXT: scf.yield %[[NEG]]
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @hoist_across_pure_if(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = scf.if %cond -> (tensor<16x16xf32, #mma>) {
        %sum = arith.addf %d0, %acc : tensor<16x16xf32, #mma>
        scf.yield %sum : tensor<16x16xf32, #mma>
      } else {
        %neg = arith.negf %d0 : tensor<16x16xf32, #mma>
        scf.yield %neg : tensor<16x16xf32, #mma>
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @sink_across_pure_if
  // CHECK: scf.for
  // CHECK-NEXT: %[[ACC:.*]] = scf.if %arg7
  // CHECK-NEXT: %[[SUM:.*]] = arith.addf
  // CHECK-NEXT: scf.yield %[[SUM]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: %[[NEG:.*]] = arith.negf
  // CHECK-NEXT: scf.yield %[[NEG]]
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot %arg1, %arg2, %[[ACC]]
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @sink_across_pure_if(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %next = scf.if %cond -> (tensor<16x16xf32, #mma>) {
        %sum = arith.addf %acc, %init : tensor<16x16xf32, #mma>
        scf.yield %sum : tensor<16x16xf32, #mma>
      } else {
        %neg = arith.negf %acc : tensor<16x16xf32, #mma>
        scf.yield %neg : tensor<16x16xf32, #mma>
      }
      %d0 = tt.dot %a0, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // Collect implicit captures as well as operands. The IV and anchor result
  // are already available; the single-use late view must move with the if.
  // CHECK-LABEL: @hoist_captured_late_view_dependency
  // CHECK: scf.for %[[IV:.*]] = %arg4
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[VIEW:.*]] = ttg.memdesc_subslice %arg0
  // CHECK-NEXT: %[[MEM:.*]] = scf.if %arg7
  // CHECK-NEXT: arith.addi %[[IV]], %arg6
  // CHECK-NEXT: arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: scf.yield %[[VIEW]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %arg0
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[MEM]]
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @hoist_captured_late_view_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %lateview = ttg.memdesc_subslice %mem[0, 0] : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      %selected = scf.if %cond -> (!ttg.memdesc<16x16xf16, #linear, #smem, mutable>) {
        %iv_next = arith.addi %iv, %step : i32
        %anchor_next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
        scf.yield %lateview : !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      } else {
        scf.yield %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      }
      %a1 = ttg.local_load %selected : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // The nested read is live in the accumulator, but is not a moved dependency.
  // CHECK-LABEL: @hoist_across_nested_readonly_if
  // CHECK: %[[FALLBACK:.*]] = ttg.convert_layout %arg3
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: %[[AUX:.*]] = scf.if %arg7
  // CHECK-NEXT: %[[INNER:.*]] = scf.if %arg8
  // CHECK-NEXT: %[[READ:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: %[[FLOAT:.*]] = arith.extf %[[READ]]
  // CHECK-NEXT: scf.yield %[[FLOAT]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %[[FALLBACK]]
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: scf.yield %[[INNER]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %[[FALLBACK]]
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[CONVERTED:.*]] = ttg.convert_layout %[[AUX]]
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[CONVERTED]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @hoist_across_nested_readonly_if(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1, %inner_cond: i1) -> tensor<16x16xf32, #mma> {
    %fallback = ttg.convert_layout %init : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %aux = scf.if %cond -> (tensor<16x16xf32, #blocked>) {
        %inner = scf.if %inner_cond -> (tensor<16x16xf32, #blocked>) {
          %read = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #blocked>
          %as_float = arith.extf %read : tensor<16x16xf16, #blocked> to tensor<16x16xf32, #blocked>
          scf.yield %as_float : tensor<16x16xf32, #blocked>
        } else {
          scf.yield %fallback : tensor<16x16xf32, #blocked>
        }
        scf.yield %inner : tensor<16x16xf32, #blocked>
      } else {
        scf.yield %fallback : tensor<16x16xf32, #blocked>
      }
      %converted = ttg.convert_layout %aux : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %converted : tensor<16x16xf32, #mma>
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // A crossed region may read, but a moved auxiliary region must be pure.
  // The memdesc-producing if implicitly captures the late read-only if.
  // CHECK-LABEL: @keep_captured_readonly_if_dependency
  // CHECK: %[[FALLBACK:.*]] = ttg.convert_layout %arg3
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: %[[LATE:.*]] = scf.if %arg7
  // CHECK-NEXT: %[[READ:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: %[[FLOAT:.*]] = arith.extf %[[READ]]
  // CHECK-NEXT: scf.yield %[[FLOAT]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %[[FALLBACK]]
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[MEM:.*]] = scf.if %arg7
  // CHECK-NEXT: arith.negf %[[LATE]]
  // CHECK-NEXT: scf.yield %arg0
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %arg0
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[MEM]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @keep_captured_readonly_if_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %fallback = ttg.convert_layout %init : tensor<16x16xf32, #mma> -> tensor<16x16xf32, #blocked>
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %late_read = scf.if %cond -> (tensor<16x16xf32, #blocked>) {
        %read = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #blocked>
        %as_float = arith.extf %read : tensor<16x16xf16, #blocked> to tensor<16x16xf32, #blocked>
        scf.yield %as_float : tensor<16x16xf32, #blocked>
      } else {
        scf.yield %fallback : tensor<16x16xf32, #blocked>
      }
      %selected = scf.if %cond -> (!ttg.memdesc<16x16xf16, #linear, #smem, mutable>) {
        %neg = arith.negf %late_read : tensor<16x16xf32, #blocked>
        scf.yield %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      } else {
        scf.yield %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      }
      %a1 = ttg.local_load %selected : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_after_if_write
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: ttg.local_store %arg1, %arg0
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_write(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.if %cond {
        ttg.local_store %a0, %mem : tensor<16x16xf16, #a> -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_after_if_barrier
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_barrier(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.if %cond {
        ttg.barrier local
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_after_if_wait
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: ttg.async_wait
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_wait(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.if %cond {
        ttg.async_wait {num = 0 : i32}
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // An immutable allocation reports empty effects before allocation analysis,
  // but is still forbidden anywhere inside a candidate region.
  // CHECK-LABEL: @keep_if_allocation_dependency
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: %[[MEM:.*]] = scf.if %arg7
  // CHECK-NEXT: %[[ALLOC:.*]] = ttg.local_alloc %arg1
  // CHECK-NEXT: scf.yield %[[ALLOC]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %arg0
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[MEM]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @keep_if_allocation_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %selected = scf.if %cond -> (!ttg.memdesc<16x16xf16, #linear, #smem>) {
        %allocated = ttg.local_alloc %a0 : (tensor<16x16xf16, #a>) -> !ttg.memdesc<16x16xf16, #linear, #smem>
        scf.yield %allocated : !ttg.memdesc<16x16xf16, #linear, #smem>
      } else {
        scf.yield %mem : !ttg.memdesc<16x16xf16, #linear, #smem>
      }
      %a1 = ttg.local_load %selected : !ttg.memdesc<16x16xf16, #linear, #smem> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // A pure if cannot move before its implicitly captured late allocation.
  // CHECK-LABEL: @keep_captured_allocation_dependency
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[FIRST]]
  // CHECK-NEXT: %[[ALLOC:.*]] = ttg.local_alloc %arg1
  // CHECK-NEXT: %[[MEM:.*]] = scf.if %arg7
  // CHECK-NEXT: scf.yield %[[ALLOC]]
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %arg0
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[MEM]]
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @keep_captured_allocation_dependency(%mem: !ttg.memdesc<16x16xf16, #linear, #smem>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %d0 : tensor<16x16xf32, #mma>
      %late_alloc = ttg.local_alloc %a0 : (tensor<16x16xf16, #a>) -> !ttg.memdesc<16x16xf16, #linear, #smem>
      %selected = scf.if %cond -> (!ttg.memdesc<16x16xf16, #linear, #smem>) {
        scf.yield %late_alloc : !ttg.memdesc<16x16xf16, #linear, #smem>
      } else {
        scf.yield %mem : !ttg.memdesc<16x16xf16, #linear, #smem>
      }
      %a1 = ttg.local_load %selected : !ttg.memdesc<16x16xf16, #linear, #smem> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // Allocate and read in this iteration, then conditionally free. Only the
  // register value is used afterwards; the input IR has no read-after-free.
  // CHECK-LABEL: @keep_before_if_dealloc
  // CHECK: scf.for
  // CHECK-NEXT: %[[MEM:.*]] = ttg.local_alloc %arg0
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %[[MEM]]
  // CHECK-NEXT: scf.if %arg6
  // CHECK-NEXT: ttg.local_dealloc %[[MEM]]
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.dot %[[A]], %arg1, %[[FIRST]]
  tt.func private @keep_before_if_dealloc(%a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %owned = ttg.local_alloc %a0 : (tensor<16x16xf16, #a>) -> !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      %a1 = ttg.local_load %owned : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      scf.if %cond {
        ttg.local_dealloc %owned : !ttg.memdesc<16x16xf16, #linear, #smem, mutable>
      }
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_after_if_unknown_call
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: tt.call @unknown_effects()
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_unknown_call(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.if %cond {
        tt.call @unknown_effects() : () -> ()
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // Effect-free loops are still boundaries, including under a pure if.
  // CHECK-LABEL: @keep_after_if_for
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: scf.for
  // CHECK: }
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_for(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.if %cond {
        scf.for %j = %lb to %ub step %step : i32 {
          scf.yield
        }
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_after_if_while
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: scf.while
  // CHECK-NEXT: scf.condition(%arg8)
  // CHECK-NEXT: } do {
  // CHECK: }
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_while(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %cond: i1, %run: i1) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.if %cond {
        scf.while : () -> () {
          scf.condition(%run)
        } do {
          scf.yield
        }
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // AsyncRegions must not be hidden by an otherwise effect-free parent.
  // CHECK-LABEL: @keep_after_if_warp_specialize
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: scf.if %arg7
  // CHECK-NEXT: ttg.warp_specialize()
  // CHECK-NEXT: default {
  // CHECK-NEXT: ttg.warp_yield
  // CHECK-NEXT: } : () -> ()
  // CHECK-NEXT: {{^ *\}$}}
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_after_if_warp_specialize(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a4>, %b0: tensor<16x16xf16, #b4>, %init: tensor<16x16xf32, #mma4>, %lb: i32, %ub: i32, %step: i32, %cond: i1) -> tensor<16x16xf32, #mma4> attributes {"ttg.num-warps" = 4 : i32} {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma4>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a4> * tensor<16x16xf16, #b4> -> tensor<16x16xf32, #mma4>
      scf.if %cond {
        ttg.warp_specialize()
        default {
          ttg.warp_yield
        } : () -> ()
      }
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a4>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a4> * tensor<16x16xf16, #b4> -> tensor<16x16xf32, #mma4>
      scf.yield %d1 : tensor<16x16xf32, #mma4>
    }
    tt.return %out : tensor<16x16xf32, #mma4>
  }

  tt.func private @pure_scalar_add(%lhs: f32, %rhs: f32) -> f32 {
    %sum = arith.addf %lhs, %rhs : f32
    tt.return %sum : f32
  }

  // The combiner is a valid pure scalar computation, but tt.call has unknown
  // effects. The reduce parent's Pure trait must not hide those effects.
  // CHECK-LABEL: @keep_reduce_with_unknown_call
  // CHECK: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[ROWS:.*]] = "tt.reduce"
  // CHECK: %[[SUM:.*]] = tt.call @pure_scalar_add
  // CHECK-NEXT: tt.reduce.return %[[SUM]]
  // CHECK-NEXT: })
  // CHECK-NEXT: %[[EXPANDED:.*]] = tt.expand_dims %[[ROWS]]
  // CHECK-NEXT: %[[BROADCAST:.*]] = tt.broadcast %[[EXPANDED]]
  // CHECK-NEXT: %[[CONVERTED:.*]] = ttg.convert_layout %[[BROADCAST]]
  // CHECK-NEXT: %[[ACC:.*]] = arith.addf %[[FIRST]], %[[CONVERTED]]
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[ACC]]
  tt.func private @keep_reduce_with_unknown_call(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32, %values: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %rows = "tt.reduce"(%values) <{axis = 1 : i32}> ({
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = tt.call @pure_scalar_add(%lhs, %rhs) : (f32, f32) -> f32
        tt.reduce.return %sum : f32
      }) : (tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %expanded = tt.expand_dims %rows {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
      %broadcast = tt.broadcast %expanded : tensor<16x1xf32, #blocked> -> tensor<16x16xf32, #blocked>
      %converted = ttg.convert_layout %broadcast : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #mma>
      %next = arith.addf %d0, %converted : tensor<16x16xf32, #mma>
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d1 = tt.dot %a1, %b0, %next : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }

  // CHECK-LABEL: @keep_general_shared_reader
  // CHECK: scf.for
  // CHECK-NEXT: %[[LOAD:.*]] = ttg.local_load
  // CHECK-NEXT: arith.negf %[[LOAD]]
  // CHECK-NEXT: tt.dot
  // CHECK-NEXT: tt.dot
  tt.func private @keep_general_shared_reader(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %value = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #blocked>
      %neg = arith.negf %value : tensor<16x16xf16, #blocked>
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a0, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @keep_non_v2_reader
  // CHECK: scf.for
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_non_v2_reader(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @keep_without_cc89_target
  // CHECK: scf.for
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: tt.dot %[[A]], %arg2, %[[FIRST]]
  tt.func private @keep_without_cc89_target(%mem: !ttg.memdesc<16x16xf16, #linear, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %mem : !ttg.memdesc<16x16xf16, #linear, #smem, mutable> -> tensor<16x16xf16, #a>
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b0, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }
}

// -----

#mma = #ttg.ppu_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [16, 16, 1, 1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @legacy_cc80_still_reorders
  // CHECK: scf.for
  // CHECK-NEXT: %[[FIRST:.*]] = tt.dot
  // CHECK-NEXT: %[[A:.*]] = ttg.local_load %arg0
  // CHECK-NEXT: %[[B:.*]] = ttg.local_load %arg1
  // CHECK-NEXT: tt.dot %[[A]], %[[B]], %[[FIRST]]
  tt.func private @legacy_cc80_still_reorders(%amem: !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>, %bmem: !ttg.memdesc<16x16xf16, #aiu, #smem, mutable>, %a0: tensor<16x16xf16, #a>, %b0: tensor<16x16xf16, #b>, %init: tensor<16x16xf32, #mma>, %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    %out = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (tensor<16x16xf32, #mma>) : i32 {
      %a1 = ttg.local_load %amem : !ttg.memdesc<16x16xf16, #aiu, #smem, mutable> -> tensor<16x16xf16, #a>
      %b1 = ttg.local_load %bmem : !ttg.memdesc<16x16xf16, #aiu, #smem, mutable> -> tensor<16x16xf16, #b>
      %d0 = tt.dot %a0, %b0, %acc : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      %d1 = tt.dot %a1, %b1, %d0 : tensor<16x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<16x16xf32, #mma>
      scf.yield %d1 : tensor<16x16xf32, #mma>
    }
    tt.return %out : tensor<16x16xf32, #mma>
  }
}
