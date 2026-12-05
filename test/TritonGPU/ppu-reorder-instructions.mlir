// RUN: triton-opt %s -split-input-file -tritonppugpu-reorder-instructions | FileCheck %s --enable-var-scope

#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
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
