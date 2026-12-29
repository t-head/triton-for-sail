// RUN: triton-opt %s -split-input-file -allocate-shared-memory-ppu=compute-capability=90 -convert-triton-gpu-to-llvm-ppu=compute-capability=90 -convert-ppu-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Verify two-phase ldmatrix batching, exact lane-routing arithmetic
  // (half = lane >= 16, gid = lane >> 2, tid4 = lane & 3,
  // gidRot = (gid >> 1) | ((gid & 1) << 2), rotLane = (gidRot << 2) | tid4),
  // exact prmt selectors (0x6420 = 25632, 0x7531 = 30001), complete 3-shuffle
  // + 3-select unpermute SSA wiring, and end-to-end wiring into WGMMA.
  //
  // CHECK-LABEL: llvm.func @ppu0017_wgmma_fp8_transposed_op_a
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK-DAG: %[[C1:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-DAG: %[[C2:.*]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK-DAG: %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK-DAG: %[[C16:.*]] = llvm.mlir.constant(16 : i32) : i32
  // CHECK-DAG: %[[C31:.*]] = llvm.mlir.constant(31 : i32) : i32
  // CHECK-DAG: %[[MASK:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-DAG: %[[SEL_EVEN:.*]] = llvm.mlir.constant(25632 : i32) : i32
  // CHECK-DAG: %[[SEL_ODD:.*]] = llvm.mlir.constant(30001 : i32) : i32
  // CHECK: %[[LANE:.*]] = llvm.urem
  // CHECK: %[[HALF:.*]] = llvm.icmp "uge" %[[LANE]], %[[C16]] : i32
  // CHECK-NEXT: %[[GID:.*]] = llvm.lshr %[[LANE]], %[[C2]] : i32
  // CHECK-NEXT: %[[TID4:.*]] = llvm.and %[[LANE]], %[[C3]] : i32
  // CHECK-NEXT: %[[GID_LSB:.*]] = llvm.and %[[GID]], %[[C1]] : i32
  // CHECK-NEXT: %[[GID_HI:.*]] = llvm.shl %[[GID_LSB]], %[[C2]] : i32
  // CHECK-NEXT: %[[GID_LO:.*]] = llvm.lshr %[[GID]], %[[C1]] : i32
  // CHECK-NEXT: %[[GID_ROT:.*]] = llvm.or %[[GID_LO]], %[[GID_HI]] : i32
  // CHECK-NEXT: %[[ROT_HI:.*]] = llvm.shl %[[GID_ROT]], %[[C2]] : i32
  // CHECK-NEXT: %[[ROT_LANE:.*]] = llvm.or %[[ROT_HI]], %[[TID4]] : i32
  // Both 16x32 tiles issue ldmatrix before convergent warp shuffles.
  // CHECK: %[[MAT0:.*]] = llvm.inline_asm {{.*}} "ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: %[[MAT1:.*]] = llvm.inline_asm {{.*}} "ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // Tile 0: unpack r0..r3, 4 prmt.b32 (even/odd pairs), 2 x (select, bfly 16, 2x select, 2x idx rotLane).
  // CHECK: %[[R0:.*]] = llvm.extractvalue %[[MAT0]][0]
  // CHECK-NEXT: %[[R1:.*]] = llvm.extractvalue %[[MAT0]][1]
  // CHECK-NEXT: %[[R2:.*]] = llvm.extractvalue %[[MAT0]][2]
  // CHECK-NEXT: %[[R3:.*]] = llvm.extractvalue %[[MAT0]][3]
  // CHECK-NEXT: %[[A0:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[R0]], %[[R1]], %[[SEL_EVEN]]
  // CHECK-NEXT: %[[A1:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[R0]], %[[R1]], %[[SEL_ODD]]
  // CHECK-NEXT: %[[A2:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[R2]], %[[R3]], %[[SEL_EVEN]]
  // CHECK-NEXT: %[[A3:.*]] = llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[R2]], %[[R3]], %[[SEL_ODD]]
  // CHECK-NEXT: %[[S0:.*]] = llvm.select %[[HALF]], %[[A0]], %[[A1]] : i1, i32
  // CHECK-NEXT: %[[V0:.*]] = nvvm.shfl.sync bfly %[[MASK]], %[[S0]], %[[C16]], %[[C31]] : i32 -> i32
  // CHECK-NEXT: %[[C0:.*]] = llvm.select %[[HALF]], %[[V0]], %[[A0]] : i1, i32
  // CHECK-NEXT: %[[C1V:.*]] = llvm.select %[[HALF]], %[[A1]], %[[V0]] : i1, i32
  // CHECK-NEXT: %[[U0:.*]] = nvvm.shfl.sync idx %[[MASK]], %[[C0]], %[[ROT_LANE]], %[[C31]] : i32 -> i32
  // CHECK-NEXT: %[[U1:.*]] = nvvm.shfl.sync idx %[[MASK]], %[[C1V]], %[[ROT_LANE]], %[[C31]] : i32 -> i32
  // CHECK-NEXT: %[[S1:.*]] = llvm.select %[[HALF]], %[[A2]], %[[A3]] : i1, i32
  // CHECK-NEXT: %[[V1:.*]] = nvvm.shfl.sync bfly %[[MASK]], %[[S1]], %[[C16]], %[[C31]] : i32 -> i32
  // CHECK-NEXT: %[[C2V:.*]] = llvm.select %[[HALF]], %[[V1]], %[[A2]] : i1, i32
  // CHECK-NEXT: %[[C3V:.*]] = llvm.select %[[HALF]], %[[A3]], %[[V1]] : i1, i32
  // CHECK-NEXT: %[[U2:.*]] = nvvm.shfl.sync idx %[[MASK]], %[[C2V]], %[[ROT_LANE]], %[[C31]] : i32 -> i32
  // CHECK-NEXT: %[[U3:.*]] = nvvm.shfl.sync idx %[[MASK]], %[[C3V]], %[[ROT_LANE]], %[[C31]] : i32 -> i32
  // CHECK-NEXT: llvm.bitcast %[[U0]] : i32 to vector<4xi8>
  // Tile 1: unpack from MAT1, 4 prmt.b32 + 2 x (bfly 16, idx, idx).
  // CHECK: %[[T1R0:.*]] = llvm.extractvalue %[[MAT1]][0]
  // CHECK-NEXT: %[[T1R1:.*]] = llvm.extractvalue %[[MAT1]][1]
  // CHECK-NEXT: %[[T1R2:.*]] = llvm.extractvalue %[[MAT1]][2]
  // CHECK-NEXT: %[[T1R3:.*]] = llvm.extractvalue %[[MAT1]][3]
  // CHECK-NEXT: llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[T1R0]], %[[T1R1]], %[[SEL_EVEN]]
  // CHECK-NEXT: llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[T1R0]], %[[T1R1]], %[[SEL_ODD]]
  // CHECK-NEXT: llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[T1R2]], %[[T1R3]], %[[SEL_EVEN]]
  // CHECK-NEXT: llvm.inline_asm {{.*}} "ppu.prmt.b32 {{.*}} %[[T1R2]], %[[T1R3]], %[[SEL_ODD]]
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C16]], %[[C31]]
  // CHECK: nvvm.shfl.sync idx %[[MASK]], {{.*}}, %[[ROT_LANE]], %[[C31]]
  // CHECK: nvvm.shfl.sync idx %[[MASK]], {{.*}}, %[[ROT_LANE]], %[[C31]]
  // CHECK: nvvm.shfl.sync bfly %[[MASK]], {{.*}}, %[[C16]], %[[C31]]
  // CHECK: nvvm.shfl.sync idx %[[MASK]], {{.*}}, %[[ROT_LANE]], %[[C31]]
  // CHECK: nvvm.shfl.sync idx %[[MASK]], {{.*}}, %[[ROT_LANE]], %[[C31]]
  // CHECK: wgmma.mma_async
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_wgmma_fp8_transposed_op_a(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v4>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v4>
    %dot = ttpg.warp_group_dot %a_reg, %b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma_v4>
    %waited = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma_v4>
    tt.store %out, %waited : tensor<64x16x!tt.ptr<f32>, #mma_v4>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 2}>
#shared_a_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#shared_b_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Non-N8 PPU0017 MMA v3 dot with BOTH opIdx = 0 (A) and opIdx = 1 (B)
  // transposed in SMEM, wired end-to-end into tt.dot + tt.store.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3_fp8_transposed_op_a_and_b
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK-DAG: %[[AB_MASK:.*]] = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-DAG: %[[AB_C31:.*]] = llvm.mlir.constant(31 : i32) : i32
  // CHECK-DAG: %[[AB_C16:.*]] = llvm.mlir.constant(16 : i32) : i32
  // CHECK-DAG: %[[AB_EVEN:.*]] = llvm.mlir.constant(25632 : i32) : i32
  // CHECK-DAG: %[[AB_ODD:.*]] = llvm.mlir.constant(30001 : i32) : i32
  // Operand A:
  // CHECK: %[[A_HALF:.*]] = llvm.icmp "uge" {{.*}}, %[[AB_C16]] : i32
  // CHECK: %[[A_GID_ROT:.*]] = llvm.or
  // CHECK: %[[A_ROT_LANE:.*]] = llvm.or
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_ODD]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_ODD]]
  // CHECK: nvvm.shfl.sync bfly %[[AB_MASK]], {{.*}}, %[[AB_C16]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[A_ROT_LANE]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[A_ROT_LANE]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync bfly %[[AB_MASK]], {{.*}}, %[[AB_C16]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[A_ROT_LANE]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[A_ROT_LANE]], %[[AB_C31]]
  // Operand B:
  // CHECK: %[[B_HALF:.*]] = llvm.icmp "uge" {{.*}}, %[[AB_C16]] : i32
  // CHECK: %[[B_GID_ROT:.*]] = llvm.or
  // CHECK: %[[B_ROT_LANE:.*]] = llvm.or
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_ODD]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[AB_ODD]]
  // CHECK: nvvm.shfl.sync bfly %[[AB_MASK]], {{.*}}, %[[AB_C16]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[B_ROT_LANE]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[B_ROT_LANE]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync bfly %[[AB_MASK]], {{.*}}, %[[AB_C16]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[B_ROT_LANE]], %[[AB_C31]]
  // CHECK: nvvm.shfl.sync idx %[[AB_MASK]], {{.*}}, %[[B_ROT_LANE]], %[[AB_C31]]
  // CHECK: llvm.inline_asm {{.*}}mma.sync
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_mma_v3_fp8_transposed_op_a_and_b(
      %out: tensor<32x32x!tt.ptr<f32>, #mma_v3>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<32x32xf8E4M3FN, #shared_a_trans, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<32x32xf8E4M3FN, #shared_b_trans, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<32x32xf8E4M3FN, #shared_a_trans, #smem, mutable> -> tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    %b_reg = ttg.local_load %b : !ttg.memdesc<32x32xf8E4M3FN, #shared_b_trans, #smem, mutable> -> tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma_v3>
    %dot = tt.dot %a_reg, %b_reg, %zero {inputPrecision = 0 : i32} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<32x32xf32, #mma_v3>
    tt.store %out, %dot : tensor<32x32x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3_i8_transposed_op_a
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK-DAG: %[[C16:.*]] = llvm.mlir.constant(16 : i32) : i32
  // CHECK-DAG: %[[SEL_EVEN:.*]] = llvm.mlir.constant(25632 : i32) : i32
  // CHECK-DAG: %[[SEL_ODD:.*]] = llvm.mlir.constant(30001 : i32) : i32
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_ODD]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_ODD]]
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C16]]
  // CHECK: nvvm.shfl.sync idx
  // CHECK: nvvm.shfl.sync idx
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C16]]
  // CHECK: nvvm.shfl.sync idx
  // CHECK: nvvm.shfl.sync idx
  // CHECK: llvm.bitcast {{.*}} : i32 to vector<4xi8>
  // CHECK: st.global
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_mma_v3_i8_transposed_op_a(
      %out: tensor<64x32x!tt.ptr<i8>, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xi8, #shared_a_trans, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xi8, #shared_a_trans, #smem, mutable> -> tensor<64x32xi8, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    tt.store %out, %a_reg : tensor<64x32x!tt.ptr<i8>, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Nonzero subslice [64, 0] of 128x64 transposed NVMMAShared buffer:
  // verifies nonzero affine offset propagation into ldmatrix address XOR,
  // complete prmt + shuffle sequences, and wiring into WGMMA.
  //
  // CHECK-LABEL: llvm.func @ppu0017_wgmma_fp8_transposed_subslice
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK-DAG: %[[C4096:.*]] = llvm.mlir.constant(4096 : i32) : i32
  // CHECK-DAG: %[[C64:.*]] = llvm.mlir.constant(64 : i32) : i32
  // CHECK-DAG: %[[C16:.*]] = llvm.mlir.constant(16 : i32) : i32
  // CHECK-DAG: %[[SEL_EVEN:.*]] = llvm.mlir.constant(25632 : i32) : i32
  // CHECK-DAG: %[[SEL_ODD:.*]] = llvm.mlir.constant(30001 : i32) : i32
  // CHECK: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
  // CHECK: %[[SUB_M:.*]] = llvm.add {{.*}}, %[[C64]] : i32
  // CHECK: %[[SUB_HI:.*]] = llvm.select {{.*}}, %[[C4096]] : i1, i32
  // CHECK: %[[AFF_OR:.*]] = llvm.or disjoint %[[SUB_HI]], {{.*}} : i32
  // CHECK: %[[AFF_OFF:.*]] = llvm.xor {{.*}}, %[[AFF_OR]] : i32
  // CHECK: %[[REG_BASE:.*]] = llvm.xor {{.*}}, %[[AFF_OFF]] : i32
  // CHECK: %[[OFF0:.*]] = llvm.xor %[[REG_BASE]], {{.*}} : i32
  // CHECK-NEXT: %[[PTR0:.*]] = llvm.getelementptr inbounds %[[SMEM]][%[[OFF0]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
  // CHECK-NEXT: %[[ADDR0:.*]] = llvm.ptrtoint %[[PTR0]] : !llvm.ptr<3> to i32
  // CHECK-NEXT: llvm.inline_asm {{.*}} "ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}} %[[ADDR0]]
  // CHECK-NEXT: %[[OFF1:.*]] = llvm.xor %[[REG_BASE]], {{.*}} : i32
  // CHECK-NEXT: %[[PTR1:.*]] = llvm.getelementptr inbounds %[[SMEM]][%[[OFF1]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
  // CHECK-NEXT: %[[ADDR1:.*]] = llvm.ptrtoint %[[PTR1]] : !llvm.ptr<3> to i32
  // CHECK-NEXT: llvm.inline_asm {{.*}} "ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}} %[[ADDR1]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_ODD]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_EVEN]]
  // CHECK: ppu.prmt.b32 {{.*}}, %[[SEL_ODD]]
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C16]]
  // CHECK: nvvm.shfl.sync idx
  // CHECK: nvvm.shfl.sync idx
  // CHECK: nvvm.shfl.sync bfly {{.*}}, %[[C16]]
  // CHECK: nvvm.shfl.sync idx
  // CHECK: nvvm.shfl.sync idx
  // CHECK: wgmma.mma_async
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_wgmma_fp8_transposed_subslice(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v4>) {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable>
    %sub = ttg.memdesc_subslice %alloc[64, 0] : !ttg.memdesc<128x64xf8E4M3FN, #shared_t, #smem, mutable> -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable, 128x64>
    %a_reg = ttg.local_load %sub : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable, 128x64> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v4>
    %dot = ttpg.warp_group_dot %a_reg, %b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma_v4>
    %waited = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma_v4>
    tt.store %out, %waited : tensor<64x16x!tt.ptr<f32>, #mma_v4>
    tt.return
  }
}

// -----

#mma_v3n8 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8], vecSize = 2}>
#shared_a_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // PPU0017 N8 MMA operand A still uses a 16x32 tile and takes the fast path.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3n8_op_a_transposed
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK: llvm.inline_asm {{.*}}mma.sync
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_mma_v3n8_op_a_transposed(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3n8, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3n8>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_a_trans, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_a_trans, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3n8, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3n8>
    %dot = tt.dot %a_reg, %b, %zero {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3n8, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3n8, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3n8>
    tt.store %out, %dot : tensor<64x16x!tt.ptr<f32>, #mma_v3n8>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_a_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Broadcast across warps (16x32 with warpsPerCTA = [4, 1]) exercising
  // broadcastAs and multi-buffered memdesc_index provenance.
  //
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3_broadcast_and_memdesc_index
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK: llvm.inline_asm {{.*}}mma.sync
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_mma_v3_broadcast_and_memdesc_index(
      %stage: i32,
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<16x16x!tt.ptr<f32>, #mma_v3>) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x16x32xf8E4M3FN, #shared_a_trans, #smem, mutable>
    %a = ttg.memdesc_index %buf[%stage] : !ttg.memdesc<2x16x32xf8E4M3FN, #shared_a_trans, #smem, mutable> -> !ttg.memdesc<16x32xf8E4M3FN, #shared_a_trans, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<16x32xf8E4M3FN, #shared_a_trans, #smem, mutable> -> tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma_v3>
    %dot = tt.dot %a_reg, %b, %zero {inputPrecision = 0 : i32} : tensor<16x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<16x16xf32, #mma_v3>
    tt.store %out, %dot : tensor<16x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_nt = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_wgmma_fp8_nontransposed_skips_prmt
  // CHECK-NOT: ppu.prmt.b32
  tt.func @ppu0017_wgmma_fp8_nontransposed_skips_prmt(%src: !ttg.memdesc<64x64xf8E4M3FN, #shared_nt, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xf8E4M3FN, #shared_nt, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v3n8 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8], vecSize = 2}>
#shared_b_trans = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @ppu0017_mma_v3n8_op_b_skips_trans8b
  // CHECK-NOT: ppu.prmt.b32
  tt.func @ppu0017_mma_v3n8_op_b_skips_trans8b(%src: !ttg.memdesc<32x32xf8E4M3FN, #shared_b_trans, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<32x32xf8E4M3FN, #shared_b_trans, #smem, mutable> -> tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3n8, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_vec8 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Sub-16B swizzle (vec = 8) breaks 16B alignment across lane bases and must
  // fall back without emitting ldmatrix.x4.trans + prmt.
  //
  // CHECK-LABEL: llvm.func @ppu0017_sub16b_swizzle_vec8_skips_trans8b
  // CHECK-NOT: ppu.ldmatrix
  // CHECK-NOT: ppu.prmt.b32
  tt.func @ppu0017_sub16b_swizzle_vec8_skips_trans8b(%src: !ttg.memdesc<64x32xf8E4M3FN, #shared_vec8, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x32xf8E4M3FN, #shared_vec8, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Explicit alignment = 8 on local_alloc cannot prove 16B base alignment and
  // must retain the scalar shared-memory load fallback.
  //
  // CHECK-LABEL: llvm.func @ppu0017_local_alloc_align8_skips_trans8b
  // CHECK-NOT: ppu.ldmatrix
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: wgmma.mma_async
  tt.func @ppu0017_local_alloc_align8_skips_trans8b(
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v4>) {
    %a = ttg.local_alloc {alignment = 8 : i32} : () -> !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v4>
    %dot = ttpg.warp_group_dot %a_reg, %b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma_v4>
    %waited = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma_v4>
    tt.store %out, %waited : tensor<64x16x!tt.ptr<f32>, #mma_v4>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_lin_align16 = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [0, 1], [0, 2], [0, 4], [0, 8], [0, 16]]}, alignment = 16>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Positive control: local_alloc with shared_linear alignment = 16 proves
  // 16B base alignment and takes the ldmatrix.x4.trans + prmt fast path.
  //
  // CHECK-LABEL: llvm.func @ppu0017_shared_linear_align16_takes_trans8b
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
  // CHECK: ppu.prmt.b32
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: nvvm.shfl.sync idx
  // CHECK: llvm.inline_asm {{.*}}mma.sync
  // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  tt.func @ppu0017_shared_linear_align16_takes_trans8b(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_lin_align16, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_lin_align16, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %dot = tt.dot %a_reg, %b, %zero {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
    tt.store %out, %dot : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v3 = #ttg.ppu_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16], vecSize = 2}>
#shared_lin_align8 = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [0, 1], [0, 2], [0, 4], [0, 8], [0, 16]]}, alignment = 8>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // local_alloc with shared_linear alignment = 8 cannot prove 16B base
  // alignment even though all relative row offsets are 16B-aligned.
  //
  // CHECK-LABEL: llvm.func @ppu0017_shared_linear_align8_skips_trans8b
  // CHECK-NOT: ppu.ldmatrix
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: llvm.inline_asm {{.*}}mma.sync
  tt.func @ppu0017_shared_linear_align8_skips_trans8b(
      %b: tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v3>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf8E4M3FN, #shared_lin_align8, #smem, mutable>
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x32xf8E4M3FN, #shared_lin_align8, #smem, mutable> -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v3>
    %dot = tt.dot %a_reg, %b, %zero {inputPrecision = 0 : i32} : tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v3, kWidth = 4}>> * tensor<32x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma_v3, kWidth = 4}>> -> tensor<64x16xf32, #mma_v3>
    tt.store %out, %dot : tensor<64x16x!tt.ptr<f32>, #mma_v3>
    tt.return
  }
}

// -----

#mma_v4 = #ttg.ppu_mma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], vecSize = 2}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Unproven function-argument memdesc (caller may have passed a local_alloc
  // with a smaller alignment override) conservatively retains scalar fallback.
  //
  // CHECK-LABEL: llvm.func @ppu0017_func_arg_memdesc_skips_trans8b
  // CHECK-NOT: ppu.ldmatrix
  // CHECK-NOT: ppu.prmt.b32
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: wgmma.mma_async
  tt.func @ppu0017_func_arg_memdesc_skips_trans8b(
      %a: !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable>,
      %b: !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable>,
      %out: tensor<64x16x!tt.ptr<f32>, #mma_v4>) {
    %a_reg = ttg.local_load %a : !ttg.memdesc<64x64xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma_v4>
    %dot = ttpg.warp_group_dot %a_reg, %b, %zero {inputPrecision = 0 : i32, maxNumImpreciseAcc = 1073741824 : i32} : tensor<64x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma_v4, kWidth = 4}>> * !ttg.memdesc<64x16xf8E4M3FN, #shared_t, #smem, mutable> -> tensor<64x16xf32, #mma_v4>
    %waited = ttpg.warp_group_dot_wait %dot {pendings = 0 : i32} : tensor<64x16xf32, #mma_v4>
    tt.store %out, %waited : tensor<64x16x!tt.ptr<f32>, #mma_v4>
    tt.return
  }
}

// -----

#blocked_f32 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_f32 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // Non-dot_op 2D local_load cleanly skips the transposed 8-bit fast path.
  //
  // CHECK-LABEL: llvm.func @ppu0017_non_dot_op_local_load_skips_trans8b
  // CHECK-NOT: ppu.prmt.b32
  tt.func @ppu0017_non_dot_op_local_load_skips_trans8b(
      %src: !ttg.memdesc<16x16xf32, #shared_f32, #smem, mutable>,
      %out: tensor<16x16x!tt.ptr<f32>, #blocked_f32>) {
    %0 = ttg.local_load %src : !ttg.memdesc<16x16xf32, #shared_f32, #smem, mutable> -> tensor<16x16xf32, #blocked_f32>
    tt.store %out, %0 : tensor<16x16x!tt.ptr<f32>, #blocked_f32>
    tt.return
  }
}
