// RUN: triton-opt %s -split-input-file --verify-diagnostics --tritonppu-standardize-aiu-shared | FileCheck %s --check-prefix=LAYOUT
// RUN: triton-opt %s -split-input-file --verify-diagnostics --tritonppu-standardize-aiu-shared --allocate-shared-memory-ppu='compute-capability=80 enable-tix-ldmatrix-swzl=false' --convert-triton-gpu-to-llvm-ppu='compute-capability=80 enable-tix-ldmatrix-swzl=false' | FileCheck %s --check-prefix=LLVM
// RUN: triton-opt %s -split-input-file --verify-diagnostics --tritonppu-standardize-aiu-shared --allocate-shared-memory-ppu='compute-capability=80 enable-tix-ldmatrix-swzl=true' --convert-triton-gpu-to-llvm-ppu='compute-capability=80 enable-tix-ldmatrix-swzl=true' | FileCheck %s --check-prefix=LLVM

#flat = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [32, 32, 1, 1, 2], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @aiu_v1_f16(%P: !tt.ptr<f16>, %Q: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i64
    %a = ttg.local_alloc : () -> !ttg.memdesc<32x32xf16, #aiu, #smem, mutable>
    %token = ttpg.async_aiu_copy_global_to_local %P[%c0, %c0][%c32, %c32] %a : !tt.ptr<f16> -> !ttg.memdesc<32x32xf16, #aiu, #smem, mutable>
    %out = ttg.local_load %a : !ttg.memdesc<32x32xf16, #aiu, #smem, mutable> -> tensor<32x32xf16, #blocked>
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32, #flat>
    %indices = tt.reshape %range : tensor<1024xi32, #flat> -> tensor<32x32xi32, #blocked>
    %base = tt.splat %Q : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %base, %indices : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %ptrs, %out : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
// LAYOUT: #ttg.ppu_aiu_shared<{versionMajor = 1
// LAYOUT-LABEL: tt.func public @aiu_v1_f16
// LAYOUT: ttpg.async_aiu_copy_global_to_local
// LAYOUT: ttg.local_load
// LAYOUT: tt.store
// LLVM-LABEL: llvm.func @aiu_v1_f16
// LLVM: ppu.cp.async.aiu
// LLVM: llvm.load
// LLVM-NOT: ppu.ldmatrix.swzl.sync.bulk.tensor
// LLVM: llvm.return

// -----

#flat = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [32, 32, 1, 1, 4], order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @aiu_v1_f32_transpose(%P: !tt.ptr<f32>, %Q: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i64
    %a = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #aiu, #smem, mutable>
    %token = ttpg.async_aiu_copy_global_to_local %P[%c0, %c0][%c32, %c32] %a : !tt.ptr<f32> -> !ttg.memdesc<32x32xf32, #aiu, #smem, mutable>
    %out = ttg.local_load %a : !ttg.memdesc<32x32xf32, #aiu, #smem, mutable> -> tensor<32x32xf32, #blocked>
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32, #flat>
    %indices = tt.reshape %range : tensor<1024xi32, #flat> -> tensor<32x32xi32, #blocked>
    %base = tt.splat %Q : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base, %indices : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %ptrs, %out : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// LAYOUT: #ttg.ppu_aiu_shared<{versionMajor = 1
// LAYOUT-LABEL: tt.func public @aiu_v1_f32_transpose
// LAYOUT: ttpg.async_aiu_copy_global_to_local
// LAYOUT: ttg.local_load
// LAYOUT: tt.store
// LLVM-LABEL: llvm.func @aiu_v1_f32_transpose
// LLVM: ppu.cp.async.aiu
// LLVM: llvm.load
// LLVM-NOT: ppu.ldmatrix.swzl.sync.bulk.tensor
// LLVM: llvm.return

// -----

#flat = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [32, 32, 1, 1, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @aiu_v1_i8_staged(%P: !tt.ptr<i8>, %Q: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %index: i32) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i64
    %stages = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xi8, #aiu, #smem, mutable>
    %a = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x32x32xi8, #aiu, #smem, mutable> -> !ttg.memdesc<32x32xi8, #aiu, #smem, mutable>
    %token = ttpg.async_aiu_copy_global_to_local %P[%c0, %c0][%c32, %c32] %a : !tt.ptr<i8> -> !ttg.memdesc<32x32xi8, #aiu, #smem, mutable>
    %out = ttg.local_load %a : !ttg.memdesc<32x32xi8, #aiu, #smem, mutable> -> tensor<32x32xi8, #blocked>
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32, #flat>
    %indices = tt.reshape %range : tensor<1024xi32, #flat> -> tensor<32x32xi32, #blocked>
    %base = tt.splat %Q : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #blocked>
    %ptrs = tt.addptr %base, %indices : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %ptrs, %out : tensor<32x32x!tt.ptr<i8>, #blocked>
    tt.return
  }
}
// LAYOUT: #ttg.ppu_aiu_shared<{versionMajor = 1
// LAYOUT-LABEL: tt.func public @aiu_v1_i8_staged
// LAYOUT: ttg.memdesc_index
// LAYOUT: ttpg.async_aiu_copy_global_to_local
// LAYOUT: ttg.local_load
// LAYOUT: tt.store
// LLVM-LABEL: llvm.func @aiu_v1_i8_staged
// LLVM: ppu.cp.async.aiu
// LLVM: llvm.load
// LLVM-NOT: ppu.ldmatrix.swzl.sync.bulk.tensor
// LLVM: llvm.return

// -----

#flat = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#aiu = #ttg.ppu_aiu_shared<{versionMajor = 1, AIUStrategy = [32, 32, 1, 1, 2], order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @aiu_v1_f16_staged_transpose(%P: !tt.ptr<f16>, %Q: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %index: i32) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i64
    %stages = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #aiu, #smem, mutable>
    %a = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x32x32xf16, #aiu, #smem, mutable> -> !ttg.memdesc<32x32xf16, #aiu, #smem, mutable>
    %token = ttpg.async_aiu_copy_global_to_local %P[%c0, %c0][%c32, %c32] %a : !tt.ptr<f16> -> !ttg.memdesc<32x32xf16, #aiu, #smem, mutable>
    %out = ttg.local_load %a : !ttg.memdesc<32x32xf16, #aiu, #smem, mutable> -> tensor<32x32xf16, #blocked>
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32, #flat>
    %indices = tt.reshape %range : tensor<1024xi32, #flat> -> tensor<32x32xi32, #blocked>
    %base = tt.splat %Q : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %base, %indices : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %ptrs, %out : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
// LAYOUT: #ttg.ppu_aiu_shared<{versionMajor = 1
// LAYOUT-LABEL: tt.func public @aiu_v1_f16_staged_transpose
// LAYOUT: ttg.memdesc_index
// LAYOUT: ttpg.async_aiu_copy_global_to_local
// LAYOUT: ttg.local_load
// LAYOUT: tt.store
// LLVM-LABEL: llvm.func @aiu_v1_f16_staged_transpose
// LLVM: ppu.cp.async.aiu
// LLVM: llvm.load
// LLVM-NOT: ppu.ldmatrix.swzl.sync.bulk.tensor
// LLVM: llvm.return
