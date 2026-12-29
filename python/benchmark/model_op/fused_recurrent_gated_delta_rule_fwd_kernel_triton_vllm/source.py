# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm/source.py
# 固定公开对照：vllm-project/vllm @ 51a99565c398c8320de8131e07731c75c52eb87c
# 路径：vllm/model_executor/layers/fla/ops/fused_recurrent.py、op.py
# Apache 全文见 ../licenses/Apache-2.0.txt；保留上述原 FLA MIT 版权，
# MIT 完整许可对照见 ../licenses/flash-linear-attention-MIT.txt。
# FLA 对照：15bab370c7bf372feee445a81dc30f9ca7454786，fla/ops/gated_delta_rule/fused_recurrent.py；
# 此对照不是 vLLM 历史复制 SHA 的声明，不将原 MIT 代码改标 Apache。
# 修改通知：补回公开文件归属并修正原样/任意 BV 正确的误述，保留固定 MR 执行正文。
# MR 移除 heuristics、显式传 constexpr，exp 使用 tl.exp 对应 op.py 默认路径，不收录环境 fast 路径。
# MR 增加 BV/warps/stages override；非原地 final_state 按总 token 数分配，而公开 wrapper 仅分配 T。
# MR 外层直接调用连续化 wrapper，移除 autograd/scale 正值断言；不收录 packed-decode 或 backward。
# 每 program 串行循环 T，FP32 state/归约；一个 launch 不等于每 token 启动一个 kernel。
# 默认 initial_state=None 仍会被下层读取 dtype/stride，不能声称实际支持缺省 state；
# 原地写入还要求可用 ssm_state_indices，保留原指针/stride 行为，不扩大兼容保证。
# 原 Devices 元数据（NVIDIA Blackwell 数据中心卡）仅为 MR 元数据，不表示设备兼容或 CI 验收。

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * HV + i_hv) * V + o_v
    else:
        p_beta = beta + bos * HV + i_hv
    if not IS_KDA:
        p_g = g + bos * HV + i_hv
    else:
        p_gk = g + (bos * HV + i_hv) * K + o_k
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    b_h = tl.zeros([BV, BK], dtype=tl.float32)

    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(tl.int64)
            if state_idx <= 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        if not IS_KDA:
            b_g = tl.load(p_g).to(tl.float32)
            b_h *= tl.exp(b_g)
        else:
            b_gk = tl.load(p_gk).to(tl.float32)
            b_h *= tl.exp(b_gk[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(tl.int64)
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        if not IS_KDA:
            p_g += HV
        else:
            p_gk += HV * K
        p_beta += HV * (V if IS_BETA_HEADWISE else 1)


def fused_recurrent_gated_delta_rule_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    inplace_final_state=True,
    cu_seqlens=None,
    ssm_state_indices=None,
    num_accepted_tokens=None,
    use_qk_l2norm_in_kernel=False,
    # 保留 MR launch override。未设置时沿用公开 block/warps/stages 值，
    # 但 MR 的状态缓冲区分配及外层调用已修改，不能声称整个 wrapper 原样。
    # BV 切分 V 轴，mask 与 NV 跟随有效 BV；不保证任意非法或过大值可编译/执行。
    # BK 固定 next_power_of_2(K)，NK==1；不将 BK 暴露为自由 tiling 轴。
    BV_OVERRIDE=None,
    num_warps=None,
    num_stages=None,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    # 先计算公开默认，再使用 MR override；保留原 or 回退行为。
    BV = BV_OVERRIDE or BV
    # NV 使用有效 BV，覆盖 V 轴；这是静态索引说明，不是调度兼容验收。
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1
    launch_warps = num_warps or 1
    launch_stages = num_stages or 3

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        # MR 按每 token 的 bos+i_t 存储分配总 token 数，不是公开仅 T 的分配。
        total_tokens = B * T if cu_seqlens is None else int(cu_seqlens[-1].item())
        final_state = q.new_empty(total_tokens, HV, V, K, dtype=initial_state.dtype)

    stride_init = initial_state.stride(0)
    stride_final = final_state.stride(0)

    if ssm_state_indices is None:
        si_seq, si_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        si_seq, si_tok = ssm_state_indices.stride(0), 1
    else:
        si_seq, si_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init,
        stride_final_state_token=stride_final,
        stride_indices_seq=si_seq,
        stride_indices_tok=si_tok,
        USE_INITIAL_STATE=initial_state is not None,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        IS_VARLEN=cu_seqlens is not None,
        IS_CONTINUOUS_BATCHING=ssm_state_indices is not None,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        IS_KDA=False,
        num_warps=launch_warps,
        num_stages=launch_stages,
    )
    o = o.squeeze(0)
    return o, final_state


def fused_recurrent_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta=None,
    scale=None,
    initial_state=None,
    inplace_final_state=True,
    cu_seqlens=None,
    ssm_state_indices=None,
    num_accepted_tokens=None,
    use_qk_l2norm_in_kernel=False,
):
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(f"Batch size must be 1 when using cu_seqlens, got {q.shape[0]}")
    if scale is None:
        scale = k.shape[-1]**-0.5
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o, final_state = fused_recurrent_gated_delta_rule_fwd(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=inplace_final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return o, final_state
