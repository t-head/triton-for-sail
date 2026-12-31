// RUN: triton-opt %s -split-input-file -allocate-shared-memory-ppu=compute-capability=90 -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // 64x16 f8E4M3FN #mma -> #nvmma_shared<swizzle=64, transposed=true>:
  // 8 elements/lane -> 2 ship-paired quads -> 2 shfl.sync.bfly (4 and 8),
  // 6 ppu.prmt.b32, and 2 aligned i32 SMEM stores (zero scalar i8 stores).
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v4_local_alloc_64x16_f8e4m3_swizzle64
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // Lock down pA/pB predicates, all 11 ship-paired prmt selector constants,
  // llvm.select polarity, and SSA wiring through shfl.sync.bfly -> i32 stores:
  // CHECK-DAG: %[[S_UNPB1_T:.*]] = llvm.mlir.constant(12918 : i32) : i32
  // CHECK-DAG: %[[S_UNPB1_F:.*]] = llvm.mlir.constant(30224 : i32) : i32
  // CHECK-DAG: %[[S_UNPB0_T:.*]] = llvm.mlir.constant(12884 : i32) : i32
  // CHECK-DAG: %[[S_SHIPB_T:.*]] = llvm.mlir.constant(21520 : i32) : i32
  // CHECK-DAG: %[[S_SHIPB_F:.*]] = llvm.mlir.constant(30258 : i32) : i32
  // CHECK-DAG: %[[S_UNPA1_T:.*]] = llvm.mlir.constant(14102 : i32) : i32
  // CHECK-DAG: %[[S_UNPA1_F:.*]] = llvm.mlir.constant(29280 : i32) : i32
  // CHECK-DAG: %[[S_UNPA0_T:.*]] = llvm.mlir.constant(13588 : i32) : i32
  // CHECK-DAG: %[[S_UNPA0_F:.*]] = llvm.mlir.constant(21056 : i32) : i32
  // CHECK-DAG: %[[S_SHIPA_T:.*]] = llvm.mlir.constant(25632 : i32) : i32
  // CHECK-DAG: %[[S_SHIPA_F:.*]] = llvm.mlir.constant(30001 : i32) : i32
  // CHECK-DAG: %[[MASKB:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[MASKA:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[ANDA:.*]] = llvm.and {{.*}}, %[[MASKA]] : i32
  // CHECK: %[[PA:.*]] = llvm.icmp "ne" %[[ANDA]], %[[ZERO]] : i32
  // CHECK: %[[ANDB:.*]] = llvm.and {{.*}}, %[[MASKB]] : i32
  // CHECK: %[[PB:.*]] = llvm.icmp "ne" %[[ANDB]], %[[ZERO]] : i32
  // CHECK: %[[SEL_SHIPA:.*]] = llvm.select %[[PA]], %[[S_SHIPA_T]], %[[S_SHIPA_F]] : i1, i32
  // CHECK: %[[SEL_UNPA0:.*]] = llvm.select %[[PA]], %[[S_UNPA0_T]], %[[S_UNPA0_F]] : i1, i32
  // CHECK: %[[SEL_UNPA1:.*]] = llvm.select %[[PA]], %[[S_UNPA1_T]], %[[S_UNPA1_F]] : i1, i32
  // CHECK: %[[SEL_SHIPB:.*]] = llvm.select %[[PB]], %[[S_SHIPB_T]], %[[S_SHIPB_F]] : i1, i32
  // CHECK: %[[SEL_UNPB0:.*]] = llvm.select %[[PB]], %[[S_UNPB0_T]], %[[S_SHIPB_T]] : i1, i32
  // CHECK: %[[SEL_UNPB1:.*]] = llvm.select %[[PB]], %[[S_UNPB1_T]], %[[S_UNPB1_F]] : i1, i32
  // CHECK: %[[SHIPA:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" {{.*}}, %[[SEL_SHIPA]]
  // CHECK: %[[RECVA:.*]] = nvvm.shfl.sync  bfly {{.*}}, %[[SHIPA]], %[[MASKA]], {{.*}} : i32 -> i32
  // CHECK: %[[W0:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" {{.*}}, %[[RECVA]], %[[SEL_UNPA0]]
  // CHECK: %[[W1:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" {{.*}}, %[[RECVA]], %[[SEL_UNPA1]]
  // CHECK: %[[SHIPB:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" %[[W0]], %[[W1]], %[[SEL_SHIPB]]
  // CHECK: %[[RECVB:.*]] = nvvm.shfl.sync  bfly {{.*}}, %[[SHIPB]], %[[MASKB]], {{.*}} : i32 -> i32
  // CHECK: %[[OUT0:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" %[[W0]], %[[RECVB]], %[[SEL_UNPB0]]
  // CHECK: llvm.store %[[OUT0]], {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: %[[OUT1:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" %[[W1]], %[[RECVB]], %[[SEL_UNPB1]]
  // CHECK: llvm.store %[[OUT1]], {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v4_local_alloc_64x16_f8e4m3_swizzle64(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src : (tensor<64x16xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // 64x32 f8E5M2 #mma -> #nvmma_shared<swizzle=64, transposed=true>:
  // 16 elements/lane -> 4 quads (2 pairs) -> 4 shfl.sync.bfly + 4 aligned i32 stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v4_local_alloc_64x32_f8e5m2_swizzle64
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-DAG: %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[C8:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[C31:.*]] = llvm.mlir.constant(31 : i32) : i32
  // CHECK-DAG: %[[MASK:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C4]], %[[C31]] : i32 -> i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C8]], %[[C31]] : i32 -> i32
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C4]], %[[C31]] : i32 -> i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C8]], %[[C31]] : i32 -> i32
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v4_local_alloc_64x32_f8e5m2_swizzle64(
      %src: tensor<64x32xf8E5M2, #mma_v4>) {
    %buf = ttg.local_alloc %src : (tensor<64x32xf8E5M2, #mma_v4>) -> !ttg.memdesc<64x32xf8E5M2, #shared_t64, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // 128x16 f8E4M3FN with swizzlingByteWidth = 128:
  // 16 elements/lane -> 4 aligned i32 stores, zero scalar i8 stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v4_local_alloc_128x16_f8e4m3_swizzle128
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-DAG: %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[C8:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[C31:.*]] = llvm.mlir.constant(31 : i32) : i32
  // CHECK-DAG: %[[MASK:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C4]], %[[C31]] : i32 -> i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C8]], %[[C31]] : i32 -> i32
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C4]], %[[C31]] : i32 -> i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C8]], %[[C31]] : i32 -> i32
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v4_local_alloc_128x16_f8e4m3_swizzle128(
      %src: tensor<128x16xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src : (tensor<128x16xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<128x16xf8E4M3FN, #shared_t128, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t32 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // 64x16 f8E4M3FN with swizzlingByteWidth = 32:
  // 2 shfl.sync.bfly (4 and 8) + 2 aligned i32 stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v4_local_alloc_64x16_f8e4m3_swizzle32
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-DAG: %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[C8:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[C31:.*]] = llvm.mlir.constant(31 : i32) : i32
  // CHECK-DAG: %[[MASK:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C4]], %[[C31]] : i32 -> i32
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C8]], %[[C31]] : i32 -> i32
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v4_local_alloc_64x16_f8e4m3_swizzle32(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src : (tensor<64x16xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t32, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // LocalStoreOp into nonzero memdesc_subslice [64, 0] of 128x16 transposed
  // NVMMAShared buffer: verifies LocalStoreOpConversion + affine offset XOR +
  // 2 aligned i32 stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v4_local_store_subslice_64x16
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-DAG: %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[C8:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[C64:.*]] = llvm.mlir.constant(64 : i32) : i32
  // CHECK: llvm.add {{.*}}, %[[C64]] : i32
  // CHECK: llvm.xor {{.*}} : i32
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C4]],
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C8]],
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v4_local_store_subslice_64x16(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>) {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x16xf8E4M3FN, #shared_t64, #smem, mutable>
    %sub = ttg.memdesc_subslice %alloc[64, 0] : !ttg.memdesc<128x16xf8E4M3FN, #shared_t64, #smem, mutable> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem, mutable, 128x16>
    ttg.local_store %src, %sub : tensor<64x16xf8E4M3FN, #mma_v4> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem, mutable, 128x16>
    tt.return
  }
}

// -----

#mma_v3n8 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Single-quad 64x8 (4 elements/lane): exercises numGroups == 1 path ->
  // 2 shfl.sync.bfly (4 and 8) + 2 ppu.prmt.b32 + 1 aligned i32 store.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3n8_local_alloc_64x8_single_quad
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-DAG: %[[SB_T:.*]] = llvm.mlir.constant(12918 : i32) : i32
  // CHECK-DAG: %[[SB_F:.*]] = llvm.mlir.constant(21520 : i32) : i32
  // CHECK-DAG: %[[SA_T:.*]] = llvm.mlir.constant(14101 : i32) : i32
  // CHECK-DAG: %[[SA_F:.*]] = llvm.mlir.constant(25152 : i32) : i32
  // CHECK-DAG: %[[MASKB:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[MASKA:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[ANDA:.*]] = llvm.and {{.*}}, %[[MASKA]] : i32
  // CHECK: %[[PA:.*]] = llvm.icmp "ne" %[[ANDA]], %[[ZERO]] : i32
  // CHECK: %[[ANDB:.*]] = llvm.and {{.*}}, %[[MASKB]] : i32
  // CHECK: %[[PB:.*]] = llvm.icmp "ne" %[[ANDB]], %[[ZERO]] : i32
  // CHECK: %[[SELA:.*]] = llvm.select %[[PA]], %[[SA_T]], %[[SA_F]] : i1, i32
  // CHECK: %[[RA:.*]] = nvvm.shfl.sync  bfly {{.*}}, %[[MASKA]], {{.*}} : i32 -> i32
  // CHECK: %[[W:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" {{.*}}, %[[RA]], %[[SELA]]
  // CHECK: %[[SELB:.*]] = llvm.select %[[PB]], %[[SB_T]], %[[SB_F]] : i1, i32
  // CHECK: %[[RB:.*]] = nvvm.shfl.sync  bfly {{.*}}, %[[W]], %[[MASKB]], {{.*}} : i32 -> i32
  // CHECK: %[[OUT:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" %[[W]], %[[RB]], %[[SELB]]
  // CHECK: llvm.store %[[OUT]], {{.*}} {alignment = 4 : i64} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i32, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v3n8_local_alloc_64x8_single_quad(
      %src: tensor<64x8xf8E4M3FN, #mma_v3n8>) {
    %buf = ttg.local_alloc %src : (tensor<64x8xf8E4M3FN, #mma_v3n8>) -> !ttg.memdesc<64x8xf8E4M3FN, #shared_t64, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Explicit alignment = 2 downgrades safely from vec=4 (i32) to vec=2 (i16):
  // 2 shfl.sync.bfly (offset 4) + 4 aligned i16 stores, zero scalar i8 stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v4_local_alloc_align2_vec2_i16
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i32, !llvm.ptr<3>
  // CHECK-DAG: %[[SA_T:.*]] = llvm.mlir.constant(14101 : i32) : i32
  // CHECK-DAG: %[[SA_F:.*]] = llvm.mlir.constant(25152 : i32) : i32
  // CHECK-DAG: %[[MASKA:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[ANDA:.*]] = llvm.and {{.*}}, %[[MASKA]] : i32
  // CHECK: %[[PA:.*]] = llvm.icmp "ne" %[[ANDA]], %[[ZERO]] : i32
  // CHECK: %[[SELA:.*]] = llvm.select %[[PA]], %[[SA_T]], %[[SA_F]] : i1, i32
  // CHECK: %[[R0:.*]] = nvvm.shfl.sync  bfly {{.*}}, %[[MASKA]], {{.*}} : i32 -> i32
  // CHECK: llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" {{.*}}, %[[R0]], %[[SELA]]
  // CHECK: llvm.store {{.*}} {alignment = 2 : i64} : i16, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 2 : i64} : i16, !llvm.ptr<3>
  // CHECK: %[[R1:.*]] = nvvm.shfl.sync  bfly {{.*}}, %[[MASKA]], {{.*}} : i32 -> i32
  // CHECK: llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}}" {{.*}}, %[[R1]], %[[SELA]]
  // CHECK: llvm.store {{.*}} {alignment = 2 : i64} : i16, !llvm.ptr<3>
  // CHECK: llvm.store {{.*}} {alignment = 2 : i64} : i16, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_mma_v4_local_alloc_align2_vec2_i16(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src {alignment = 2 : i32} : (tensor<64x16xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_nt64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: non-transposed shared layout is already contiguous along registers
  // and must fall back to generic lowerLocalStore without shuffles or prmt.
  //
  // CHECK-LABEL: llvm.func @ppu0017_negative_nontransposed_shared
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.store {{.*}} : vector<2xi8>, !llvm.ptr<3>
  tt.func @ppu0017_negative_nontransposed_shared(
      %src: tensor<64x64xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src : (tensor<64x64xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<64x64xf8E4M3FN, #shared_nt64, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_pad = #ttg.padded_shared<[16:+4] {order = [0, 1], shape = [64, 16]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: PaddedSharedEncodingAttr must fall back to generic lowering.
  //
  // CHECK-LABEL: llvm.func @ppu0017_negative_padded_shared
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_negative_padded_shared(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src : (tensor<64x16xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_pad, #smem>
    tt.return
  }
}

// -----

#mma_v4_2cta = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], CGALayout = [[1, 0]], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t64_2cta = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8, CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: numCTAs > 1 must fall back to generic lowering.
  //
  // CHECK-LABEL: llvm.func @ppu0017_negative_num_ctas_2
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_negative_num_ctas_2(
      %src: tensor<128x16xf8E4M3FN, #mma_v4_2cta>) {
    %buf = ttg.local_alloc %src : (tensor<128x16xf8E4M3FN, #mma_v4_2cta>) -> !ttg.memdesc<128x16xf8E4M3FN, #shared_t64_2cta, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: explicit alignment = 1 cannot prove 2B/4B alignment and must
  // retain scalar shared-memory stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_negative_align1
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_negative_align1(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>) {
    %buf = ttg.local_alloc %src {alignment = 1 : i32} : (tensor<64x16xf8E4M3FN, #mma_v4>) -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], vecSize = 2}>
#shared_t64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative: entry-block memdesc parameter lacks local base alignment
  // provenance and must fall back to generic scalar stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_negative_entry_block_arg_local_store
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_negative_entry_block_arg_local_store(
      %src: tensor<64x16xf8E4M3FN, #mma_v4>,
      %dst: !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem, mutable>) {
    ttg.local_store %src, %dst : tensor<64x16xf8E4M3FN, #mma_v4> -> !ttg.memdesc<64x16xf8E4M3FN, #shared_t64, #smem, mutable>
    tt.return
  }
}

// -----

#blocked_1reg = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_t32 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Positive vec=2 single-group (numRegBits == 1, numGroups == 1):
  // 2 elements/lane -> 1 shfl.sync.bfly (offset 4) + 1 ppu.prmt.b32 +
  // 1 aligned i16 store (hasSecond == false path), zero scalar i8 stores.
  //
  // CHECK-LABEL: llvm.func @ppu0017_blocked_local_alloc_vec2_single_group_i16
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i32, !llvm.ptr<3>
  // CHECK-DAG: %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C4]],
  // CHECK: ppu.prmt.b32
  // CHECK: llvm.store {{.*}} {alignment = 2 : i64} : i16, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i16, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} : vector<1xi8>, !llvm.ptr<3>
  tt.func @ppu0017_blocked_local_alloc_vec2_single_group_i16(
      %src: tensor<32x8xf8E4M3FN, #blocked_1reg>) {
    %buf = ttg.local_alloc %src : (tensor<32x8xf8E4M3FN, #blocked_1reg>) -> !ttg.memdesc<32x8xf8E4M3FN, #shared_t32, #smem>
    tt.return
  }
}
