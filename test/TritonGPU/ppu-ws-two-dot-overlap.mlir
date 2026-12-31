// RUN: triton-opt %s -ppugpu-warp-specialization=num-stages=2 | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#dot_op = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory

// Tests intra-iteration 2-dot async WGMMA overlap (QK + mid ALU + PV) and
// 2-consumer-WG ping-pong scheduler barriers (named barriers 8/9, 256 threads).
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @two_dot_overlap_and_pingpong
  // CHECK: ttg.warp_specialize
  // CHECK: partition0(
  // CHECK: nvvm.barrier.arrive id = {{%.*}} number_of_threads = {{%.*}}
  // CHECK: scf.for
  // CHECK: nvvm.barrier id = {{%.*}} number_of_threads = {{%.*}}
  // CHECK: ttpg.warp_group_dot {{.*}} isAsync = true
  // CHECK: ttpg.warp_group_dot {{.*}} isAsync = true
  // CHECK: ttpg.warp_group_dot_wait {{.*}} pendings = 1 : i32
  // CHECK: nvvm.barrier.arrive id = {{%.*}} number_of_threads = {{%.*}}
  // CHECK: ttpg.warp_group_dot_wait {{.*}} pendings = 0 : i32
  // CHECK: partition1(
  // CHECK: nvvm.barrier id = {{%.*}} number_of_threads = {{%.*}}
  // CHECK: nvvm.barrier.arrive id = {{%.*}} number_of_threads = {{%.*}}
  // CHECK: scf.for
  // CHECK: ttpg.warp_group_dot_wait {{.*}} pendings = 1 : i32
  // CHECK: ttpg.warp_group_dot_wait {{.*}} pendings = 0 : i32
  tt.func @two_dot_overlap_and_pingpong(
      %q_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %k_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %v_desc: !tt.tensordesc<128x128xbf16, #shared>,
      %out: !tt.ptr<f32>,
      %n_ctx: i32) {
    %c0 = arith.constant 0 : i32
    %c128 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #mma>
    %scale = arith.constant dense<0.5> : tensor<128x128xf32, #mma>
    %q = tt.descriptor_load %q_desc[%c0, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
    %q_mem = ttg.local_alloc %q : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
    %res = scf.for %iv = %c0 to %n_ctx step %c128 iter_args(%acc = %zero) -> tensor<128x128xf32, #mma> : i32 {
      %k = tt.descriptor_load %k_desc[%iv, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %k_mem = ttg.local_alloc %k : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %k_t = ttg.memdesc_trans %k_mem {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared, #smem> -> !ttg.memdesc<128x128xbf16, #shared_t, #smem>
      %qk = ttpg.warp_group_dot %q_mem, %k_t, %zero : !ttg.memdesc<128x128xbf16, #shared, #smem> * !ttg.memdesc<128x128xbf16, #shared_t, #smem> -> tensor<128x128xf32, #mma>
      %qk2 = arith.mulf %qk, %scale : tensor<128x128xf32, #mma>
      %p = math.exp2 %qk2 : tensor<128x128xf32, #mma>
      %acc_s = arith.mulf %acc, %scale : tensor<128x128xf32, #mma>
      %v = tt.descriptor_load %v_desc[%iv, %c0] : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked>
      %v_mem = ttg.local_alloc %v : (tensor<128x128xbf16, #blocked>) -> !ttg.memdesc<128x128xbf16, #shared, #smem>
      %p_bf16 = arith.truncf %p : tensor<128x128xf32, #mma> to tensor<128x128xbf16, #mma>
      %p_op = ttg.convert_layout %p_bf16 : tensor<128x128xbf16, #mma> -> tensor<128x128xbf16, #dot_op>
      %acc_next = ttpg.warp_group_dot %p_op, %v_mem, %acc_s : tensor<128x128xbf16, #dot_op> * !ttg.memdesc<128x128xbf16, #shared, #smem> -> tensor<128x128xf32, #mma>
      scf.yield %acc_next : tensor<128x128xf32, #mma>
    } {tt.num_stages = 2 : i32, tt.warp_specialize}
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %res : tensor<128x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}
