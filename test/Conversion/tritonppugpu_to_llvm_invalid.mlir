// RUN: not triton-opt %s -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts 2>&1 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: error: failed to legalize operation 'ttg.local_atomic_scatter_rmw'
  tt.func @local_atomic_scatter_max_i16(%arg0: tensor<1xi32, #blocked>, %arg1: tensor<1xi16, #blocked>) {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw max, %0[%arg0], %arg1 {allocation.offset = 4 : i32, axis = 0 : i32} : (!ttg.memdesc<1xi16, #shared, #smem, mutable>, tensor<1xi16, #blocked>, tensor<1xi32, #blocked>) -> tensor<1xi16, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 2 : i32} : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    tt.return
  }
}
