// RUN: triton-opt %s -convert-warp-specialize-to-llvm-ppu | FileCheck %s

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 12 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: @preserve_named_barrier_and_lower_arrive
  llvm.func @preserve_named_barrier_and_lower_arrive() attributes {allocation.offset = 32 : i32} {
    // CHECK: [[P0_C8:%.*]] = llvm.mlir.constant(8 : i32)
    // CHECK: [[P0_C9:%.*]] = llvm.mlir.constant(9 : i32)
    // CHECK: [[P0_C256:%.*]] = llvm.mlir.constant(256 : i32)
    // CHECK: nvvm.barrier id = [[P0_C8]] number_of_threads = [[P0_C256]]
    // CHECK: llvm.inline_asm has_side_effects "bar.arrive 9, 256;", ""
    // CHECK: [[P1_C8:%.*]] = llvm.mlir.constant(8 : i32)
    // CHECK: [[P1_C9:%.*]] = llvm.mlir.constant(9 : i32)
    // CHECK: [[P1_C256:%.*]] = llvm.mlir.constant(256 : i32)
    // CHECK: nvvm.barrier id = [[P1_C9]] number_of_threads = [[P1_C256]]
    // CHECK: llvm.inline_asm has_side_effects "bar.arrive 8, 256;", ""
    ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8>}
    default {
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      %c8 = llvm.mlir.constant(8 : i32) : i32
      %c9 = llvm.mlir.constant(9 : i32) : i32
      %c256 = llvm.mlir.constant(256 : i32) : i32
      nvvm.barrier id = %c8 number_of_threads = %c256
      nvvm.barrier.arrive id = %c9 number_of_threads = %c256
      ttg.warp_return
    }
    partition1() num_warps(4) {
      %c8 = llvm.mlir.constant(8 : i32) : i32
      %c9 = llvm.mlir.constant(9 : i32) : i32
      %c256 = llvm.mlir.constant(256 : i32) : i32
      nvvm.barrier id = %c9 number_of_threads = %c256
      nvvm.barrier.arrive id = %c8 number_of_threads = %c256
      ttg.warp_return
    } : () -> ()
    llvm.return
  }
}
