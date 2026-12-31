# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
# 修改说明：仅增加固定来源、许可路径与修改通知，保留固定 MR 测试正文。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c
# 许可全文：../licenses/Apache-2.0.txt；本实例未验收为 CI 默认实例。
"""Tests for extend_attention_fwd — prefill/extend attention with paged KV cache."""

import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入，未使用局部仅改名；保留 RHS 求值与路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import extend_attention_fwd

TARGET_KERNEL = "_fwd_kernel"

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def reference_extend_attention(q_extend, k_extend, v_extend, qo_indptr, is_causal, sm_scale, kv_group_num):
    """Pure PyTorch reference for extend attention with no prefix (self-written)."""
    total_tokens, num_q_heads, head_dim = q_extend.shape
    _unused_num_kv_heads = k_extend.shape[1]
    head_dim_v = v_extend.shape[-1]
    batch_size = qo_indptr.shape[0] - 1
    output = torch.zeros(total_tokens, num_q_heads, head_dim_v, device=q_extend.device, dtype=torch.float32)
    for b in range(batch_size):
        q_start = qo_indptr[b].item()
        q_end = qo_indptr[b + 1].item()
        seq_len = q_end - q_start
        if seq_len == 0:
            continue
        q_b = q_extend[q_start:q_end].float()
        k_b = k_extend[q_start:q_end].float()
        v_b = v_extend[q_start:q_end].float()
        for h in range(num_q_heads):
            kv_h = h // kv_group_num
            attn = torch.matmul(q_b[:, h, :], k_b[:, kv_h, :].transpose(0, 1)) * sm_scale
            if is_causal:
                mask = torch.triu(torch.ones(seq_len, seq_len, device=q_extend.device), diagonal=1).bool()
                attn = attn.masked_fill(mask, float("-inf"))
            attn = torch.softmax(attn, dim=-1)
            output[q_start:q_end, h, :] = torch.matmul(attn, v_b[:, kv_h, :])
    return output


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("seq_len", [32, 64])
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(4, 4), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_extend_attention_no_prefix(batch_size, seq_len, num_q_heads, num_kv_heads, dtype):
    """Extend attention with no prefix (all tokens are new extend tokens)."""
    torch.manual_seed(42)
    head_dim = 64
    total_tokens = batch_size * seq_len
    kv_group_num = num_q_heads // num_kv_heads

    q_extend = torch.randn(total_tokens, num_q_heads, head_dim, device=DEVICE, dtype=dtype) * 0.1
    k_extend = torch.randn(total_tokens, num_kv_heads, head_dim, device=DEVICE, dtype=dtype) * 0.1
    v_extend = torch.randn(total_tokens, num_kv_heads, head_dim, device=DEVICE, dtype=dtype) * 0.1
    o_extend = torch.zeros(total_tokens, num_q_heads, head_dim, device=DEVICE, dtype=dtype)

    qo_indptr = torch.arange(0, (batch_size + 1) * seq_len, seq_len, device=DEVICE, dtype=torch.int32)
    kv_indptr = torch.zeros(batch_size + 1, device=DEVICE, dtype=torch.int32)
    kv_indices = torch.empty(0, device=DEVICE, dtype=torch.int64)
    k_buffer = torch.empty(1, num_kv_heads, head_dim, device=DEVICE, dtype=dtype)
    v_buffer = torch.empty(1, num_kv_heads, head_dim, device=DEVICE, dtype=dtype)

    sm_scale = 1.0 / (head_dim**0.5)
    extend_attention_fwd(
        q_extend,
        k_extend,
        v_extend,
        o_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask=None,
        is_causal=True,
        mask_indptr=None,
        max_len_extend=seq_len,
        k_scale=1.0,
        v_scale=1.0,
        sm_scale=sm_scale,
    )
    ref = reference_extend_attention(q_extend, k_extend, v_extend, qo_indptr, is_causal=True, sm_scale=sm_scale,
                                     kv_group_num=kv_group_num)
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(o_extend.float(), ref, atol=atol, rtol=2e-2)


def _reference_with_prefix(q_e, k_e, v_e, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices, sm_scale):
    """Reference for extend with paged prefix KV. Prefix keys are non-causal;
    extend keys are causal among themselves."""
    total_tokens, HQ, D = q_e.shape
    HKV = k_e.shape[1]
    g = HQ // HKV
    out = torch.zeros(total_tokens, HQ, D, device=q_e.device, dtype=torch.float32)
    bs = qo_indptr.shape[0] - 1
    for b in range(bs):
        qs, qe = qo_indptr[b].item(), qo_indptr[b + 1].item()
        sl = qe - qs
        if sl == 0:
            continue
        ks, ke = kv_indptr[b].item(), kv_indptr[b + 1].item()
        pref = ke - ks
        idx = kv_indices[ks:ke].long()
        for h in range(HQ):
            kv_h = h // g
            qh = q_e[qs:qe, h].float()
            k_pref = k_buf[idx, kv_h].float() if pref > 0 else torch.zeros(0, D, device=q_e.device)
            k_ext = k_e[qs:qe, kv_h].float()
            v_pref = v_buf[idx, kv_h].float() if pref > 0 else torch.zeros(0, D, device=q_e.device)
            v_ext = v_e[qs:qe, kv_h].float()
            k_all = torch.cat([k_pref, k_ext], dim=0)
            v_all = torch.cat([v_pref, v_ext], dim=0)
            attn = torch.matmul(qh, k_all.transpose(0, 1)) * sm_scale
            # causal only among extend part
            cmask = torch.zeros(sl, pref + sl, device=q_e.device, dtype=torch.bool)
            tri = torch.triu(torch.ones(sl, sl, device=q_e.device), diagonal=1).bool()
            cmask[:, pref:] = tri
            attn = attn.masked_fill(cmask, float("-inf"))
            attn = torch.softmax(attn, dim=-1)
            out[qs:qe, h] = torch.matmul(attn, v_all)
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_extend_attention_with_prefix(dtype):
    """Extend attention with a non-empty paged prefix KV cache."""
    torch.manual_seed(7)
    bs, HQ, HKV, D = 2, 4, 2, 64
    ext_len, pref_len = 16, 24
    total_ext = bs * ext_len
    total_pref = bs * pref_len
    _unused_g = HQ // HKV

    q_e = torch.randn(total_ext, HQ, D, device=DEVICE, dtype=dtype) * 0.1
    k_e = torch.randn(total_ext, HKV, D, device=DEVICE, dtype=dtype) * 0.1
    v_e = torch.randn(total_ext, HKV, D, device=DEVICE, dtype=dtype) * 0.1
    o_e = torch.zeros(total_ext, HQ, D, device=DEVICE, dtype=dtype)
    k_buf = torch.randn(total_pref, HKV, D, device=DEVICE, dtype=dtype) * 0.1
    v_buf = torch.randn(total_pref, HKV, D, device=DEVICE, dtype=dtype) * 0.1

    qo_indptr = torch.arange(0, (bs + 1) * ext_len, ext_len, device=DEVICE, dtype=torch.int32)
    kv_indptr = torch.arange(0, (bs + 1) * pref_len, pref_len, device=DEVICE, dtype=torch.int32)
    kv_indices = torch.arange(total_pref, device=DEVICE, dtype=torch.int64)

    sm_scale = 1.0 / (D**0.5)
    extend_attention_fwd(
        q_e,
        k_e,
        v_e,
        o_e,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask=None,
        is_causal=True,
        mask_indptr=None,
        max_len_extend=ext_len,
        k_scale=1.0,
        v_scale=1.0,
        sm_scale=sm_scale,
    )
    ref = _reference_with_prefix(q_e, k_e, v_e, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices, sm_scale)
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(o_e.float(), ref, atol=atol, rtol=2e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
