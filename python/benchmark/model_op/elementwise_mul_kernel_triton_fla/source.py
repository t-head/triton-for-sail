# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/elementwise_mul_kernel_triton_fla/source.py。
# 修改说明：补齐固定公开对照、版权及适配许可；保留固定 MR 内核正文与 STATIC_WARPS=32。
# FLA 公开对照：15bab370c7bf372feee445a81dc30f9ca7454786；不是对历史提取提交的声明。
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# FLA MIT 全文：../licenses/flash-linear-attention-MIT.txt。
# FLA 上游保留以下适配归属：
# Code adapted from
# https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_linear_cross_entropy.py
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# 适用 Liger BSD-2-Clause 全文：../licenses/Liger-Kernel-BSD-2-Clause.txt。
# 同一公开对照的原始 NOTICE：../licenses/Liger-Kernel-NOTICE.txt；其他组件范围见 ../source_audit.json。
# Liger 公开许可对照：e44a5fe86d3ee00def43913329e4c4ff70c3b416；不是对历史适配 SHA 的声明。
# 未收录 Liger utils.py 中基于 Unsloth 的 calculate_settings，不扩大该 helper 的许可适用范围。
# Fused Linear Cross Entropy — 将 lm_head matmul 与 Cross Entropy Loss 融合，避 免实例化完整 logits 张量
# Extracted from fla-org/flash-linear-attention fla/modules/fused_linear_cross_entropy.py
# Repo: https://github.com/fla-org/flash-linear-attention
# Branch: main
# Extracted at: 2026-06-17
#
# Instance: elementwise_mul_kernel_triton_fla
# Kernel: elementwise_mul_kernel
# DSL: Triton (triton.language)
# Entry point: elementwise_mul_kernel (launched directly by bench/test)
# Trigger: FLCE backward scales dx/dw/db by `do` when do != 1.0
# Launched kernels: elementwise_mul_kernel
# Scope: only this kernel; logsumexp_fwd_kernel / cross_entropy_kernel of the same
#        upstream file are covered by logsumexp_fwd_kernel_triton_triton_kernels
# Algorithm: Elementwise Multiply
# Devices: 来源 MR 标注的 NVIDIA Blackwell 数据中心卡
#
# Licensed under the MIT license.

import triton
import triton.language as tl

MAX_FUSED_SIZE = 65536 // 2
STATIC_WARPS = 32


@triton.jit
def elementwise_mul_kernel(x, g, N: tl.constexpr, B: tl.constexpr):
    i_x = tl.program_id(0).to(tl.int64)
    o_x = i_x * B + tl.arange(0, B)
    b_g = tl.load(g)
    b_x = tl.load(x + o_x, mask=o_x < N)
    tl.store(x + o_x, b_x * b_g, mask=o_x < N)
