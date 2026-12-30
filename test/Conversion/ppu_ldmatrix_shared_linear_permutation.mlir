// RUN: triton-opt %s -convert-triton-gpu-to-llvm-ppu=compute-capability=89 -reconcile-unrealized-casts | FileCheck %s

#shared = #ttg.shared_linear<{offset = [[0, 2], [0, 1], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]]}, alignment = 16>
#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @int8_shared_linear_permutation
  // CHECK: %[[LD:.*]] = ppug.ppu_ldmatrix
  // CHECK: %[[R0:.*]] = llvm.extractvalue %[[LD]][0]
  // CHECK: %[[V0:.*]] = llvm.bitcast %[[R0]]
  // CHECK: %[[C0:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[E0:.*]] = llvm.extractelement %[[V0]][%[[C0]] : i32]
  // CHECK: %[[C1:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: %[[E1:.*]] = llvm.extractelement %[[V0]][%[[C1]] : i32]
  // CHECK: %[[C2:.*]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK: %[[E2:.*]] = llvm.extractelement %[[V0]][%[[C2]] : i32]
  // CHECK: %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK: %[[E3:.*]] = llvm.extractelement %[[V0]][%[[C3]] : i32]
  // CHECK: %[[OUT:.*]] = llvm.mlir.undef
  // CHECK: llvm.insertvalue %[[E0]], %[[OUT]][0]
  // CHECK: llvm.insertvalue %[[E2]], %{{.*}}[1]
  // CHECK: llvm.insertvalue %[[E1]], %{{.*}}[2]
  // CHECK: llvm.insertvalue %[[E3]], %{{.*}}[3]
  tt.func @int8_shared_linear_permutation(%src: !ttg.memdesc<16x32xi8, #shared, #smem>, %dst: !ttg.memdesc<16x32xi8, #shared, #smem, mutable>) {
    %value = ttg.local_load %src : !ttg.memdesc<16x32xi8, #shared, #smem> -> tensor<16x32xi8, #dot_a>
    ttg.local_store %value, %dst : tensor<16x32xi8, #dot_a> -> !ttg.memdesc<16x32xi8, #shared, #smem, mutable>
    tt.return
  }
}
