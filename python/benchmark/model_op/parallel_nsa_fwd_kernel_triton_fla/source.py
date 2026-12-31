# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# 公开贡献者：https://github.com/fla-org/flash-linear-attention/graphs/contributors
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/parallel_nsa_fwd_kernel_triton_fla/source.py
# 原提取 header：fla/nsa/fla_nsa.py；未记录历史提取 SHA。
# 固定公开对照：fla-org/flash-linear-attention @ 15bab370c7bf372feee445a81dc30f9ca7454786
# 对照路径：fla/ops/nsa/parallel.py、fla/ops/utils/op.py。
# MIT 完整许可见 ../licenses/flash-linear-attention-MIT.txt；内部新增适配另适用 ../../../../LICENSE。
# 修改通知：补回公开版权与许可，增加固定来源/边界说明，中文化注释；保留固定 MR 执行正文。
# MR 移除 heuristics/autotune，内联默认 exp/log，不保留 FLA_USE_FAST_OPS 环境分支。
# MR 的 varlen 序列端点为 int32、定长偏移无显式 int64 转换；公开对照改用 int64，不追加该改动。
# 本文件只含选块 attention forward kernel；不收录 host wrapper、topk、compression、backward 或完整 NSA。
# BK 必须覆盖 K：没有 K 分块归约；G 是块维度，调用者仍须满足合法 tile/指针/布局条件。
# BV program 写不同 o 切片但重复写同一 lse；表达式不依赖 i_v 不等于无竞争或逐位一致证明。
# 无有效 causal key 时 b_acc=0；不增加空选择处理或安全保证。未执行验证，未验收为 CI 实例。

from __future__ import annotations

# 本地 lint 兼容修改：显式同名导出，保留原导入初始化与模块名称。
import torch as torch

import triton

import triton.language as tl


@triton.jit
def exp(x):
    return tl.exp(x.to(tl.float32))


@triton.jit
def log(x):
    return tl.log(x.to(tl.float32))


@triton.jit
def parallel_nsa_fwd_kernel(
    q,
    k,
    v,
    o,
    lse,
    scale,
    block_indices,
    block_counts,
    cu_seqlens_q,
    cu_seqlens_k,
    token_indices_q,
    TQ,
    TK,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    S: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_BLOCK_COUNTS: tl.constexpr,
):
    i_t, i_v, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    # k/v: [B, TK, H, *]；q: [B, TQ, HQ, K]；选块: [B, TQ, H, S]；lse: [B, TQ, HQ]。

    if IS_VARLEN:
        # token_indices_q 将展平 query 映射为序列编号及序列内位置。
        i_n, i_t = tl.load(token_indices_q + i_t * 2).to(tl.int32), tl.load(token_indices_q + i_t * 2 + 1).to(tl.int32)
        bos_q, eos_q = tl.load(cu_seqlens_q + i_n).to(tl.int32), tl.load(cu_seqlens_q + i_n + 1).to(tl.int32)
        bos_k, eos_k = tl.load(cu_seqlens_k + i_n).to(tl.int32), tl.load(cu_seqlens_k + i_n + 1).to(tl.int32)
        TQ = eos_q - bos_q
        TK = eos_k - bos_k
    else:
        bos_q, eos_q = i_b * TQ, i_b * TQ + TQ
        bos_k, eos_k = i_b * TK, i_b * TK + TK

    # 假定 query 对应序列末尾 TQ 个 token。
    Q_OFFSET = TK - TQ

    k += (bos_k * H + i_h) * K
    v += (bos_k * H + i_h) * V
    block_indices += (bos_q + i_t) * H * S + i_h * S

    # 张量形式 block_counts: [B, TQ, H]；否则使用固定 S。
    if USE_BLOCK_COUNTS:
        NS = tl.load(block_counts + (bos_q + i_t) * H + i_h)
    else:
        NS = S

    p_q = tl.make_block_ptr(q + (bos_q + i_t) * HQ * K, (HQ, K), (K, 1), (i_h * G, 0), (G, BK), (1, 0))
    # [G, BK]；q 乘 scale 后转回 q dtype，不是全程 FP32 score 输入。
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_q = (b_q * scale).to(b_q.dtype)

    p_o = tl.make_block_ptr(o + (bos_q + i_t) * HQ * V, (HQ, V), (V, 1), (i_h * G, i_v * BV), (G, BV), (1, 0))
    p_lse = lse + (bos_q + i_t) * HQ + i_h * G + tl.arange(0, G)

    # [G, BV]；在线 softmax 和输出累加使用 FP32。
    b_o = tl.zeros([G, BV], dtype=tl.float32)

    b_m = tl.full([G], float('-inf'), dtype=tl.float32)
    b_acc = tl.zeros([G], dtype=tl.float32)
    for i in range(NS):
        i_s = tl.load(block_indices + i).to(tl.int32) * BS  # 第 i 个选定 KV block 的起点。
        if i_s <= Q_OFFSET + i_t and i_s >= 0:
            p_k = tl.make_block_ptr(k, (K, TK), (1, H * K), (0, i_s), (BK, BS), (0, 1))
            p_v = tl.make_block_ptr(v, (TK, V), (H * V, 1), (i_s, i_v * BV), (BS, BV), (1, 0))
            # [BK, BS]
            b_k = tl.load(p_k, boundary_check=(0, 1))
            # [BS, BV]
            b_v = tl.load(p_v, boundary_check=(0, 1))
            # [G, BS]
            b_s = tl.dot(b_q, b_k)
            # 相对绝对 query 位置施加 causal mask。
            b_s = tl.where((Q_OFFSET + i_t >= (i_s + tl.arange(0, BS)))[None, :], b_s, float('-inf'))

            # [G]
            b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
            b_r = exp(b_mp - b_m)
            # [G, BS]
            b_p = exp(b_s - b_m[:, None])
            # [G]
            b_acc = b_acc * b_r + tl.sum(b_p, 1)
            # 概率转 q dtype 后与 V 做 dot。
            b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_q.dtype), b_v)

    b_o = b_o / b_acc[:, None]
    b_m += log(b_acc)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_lse, b_m.to(p_lse.dtype.element_ty))
