// RUN: triton-opt %s -split-input-file -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @read_only_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0 {read}
  tt.func @read_only_tma_store_wait() {
    ttpg.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }

  // CHECK-LABEL: llvm.func @full_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0{{$}}
  tt.func @full_tma_store_wait() {
    ttpg.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @fp8e4m3_to_bf16
  // CHECK: ppu.cvt.rn.f16x2.e4m3x2
  // CHECK: ppu.shr.b32
  // CHECK: ppu.cvt.rn.bf16x2.f32
  // CHECK-NOT: ppu.cvt.bf16.f16
  tt.func @fp8e4m3_to_bf16(%arg0: tensor<256xf8E4M3FN, #blocked>) {
    %0 = tt.fp_to_fp %arg0 : tensor<256xf8E4M3FN, #blocked> -> tensor<256xbf16, #blocked>
    tt.return
  }
}
