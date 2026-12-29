# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可归属及真实范围说明，保留16项、seed20、原容差，未执行。
# 参考为自写Torch softmax attention，非论文代码来源证明；保留顶层allocator副作用。
import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import _attn_fwd

TARGET_KERNEL = "_attn_fwd"
DEVICE = triton.runtime.driver.active.get_active_torch_device()


def _alloc_fn(size, align, stream):
    return torch.empty(size, dtype=torch.int8, device=DEVICE)


triton.set_allocator(_alloc_fn)


def attention(q, k, v, causal, sm_scale):
    """连续化后raw tensor路径，kernel内构造descriptor；WS/FP8/Hopper均关闭。"""
    BLOCK_M = 128
    BLOCK_N = 64
    Z, H, N_CTX, HEAD_DIM = q.shape
    o = torch.empty_like(q)
    M_tensor = torch.empty((Z * H, N_CTX), device=q.device, dtype=torch.float32)
    stage = 3 if causal else 1
    q_flat = q.contiguous().view(Z * H * N_CTX, HEAD_DIM)
    k_flat = k.contiguous().view(Z * H * N_CTX, HEAD_DIM)
    v_flat = v.contiguous().view(Z * H * N_CTX, HEAD_DIM)
    o_flat = o.view(Z * H * N_CTX, HEAD_DIM)
    grid = (triton.cdiv(N_CTX, BLOCK_M), Z * H)
    _attn_fwd[grid](
        sm_scale,
        M_tensor,
        Z,
        H,
        q_flat,
        k_flat,
        v_flat,
        o_flat,
        N_CTX,
        HEAD_DIM=HEAD_DIM,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        FP8_OUTPUT=False,
        STAGE=stage,
        warp_specialize=False,
        IS_HOPPER=False,
        num_warps=4,
        num_stages=3,
    )
    return o


def reference_attention(q, k, v, causal, sm_scale):
    """独立Torch参考：低精度QK、FP32 softmax再转输入dtype做PV。"""
    M = torch.tril(torch.ones((q.shape[2], q.shape[2]), device=DEVICE))
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    if causal:
        p[:, :, M == 0] = float("-inf")
    p = torch.softmax(p.float(), dim=-1).to(q.dtype)
    return torch.matmul(p, v)


class TestFlashAttention:

    @pytest.mark.parametrize("Z", [1, 4])
    @pytest.mark.parametrize("H", [2])
    @pytest.mark.parametrize("N_CTX", [128, 512])
    @pytest.mark.parametrize("HEAD_DIM", [64, 128])
    @pytest.mark.parametrize("causal", [False, True])
    def test_fwd(self, Z, H, N_CTX, HEAD_DIM, causal):
        torch.manual_seed(20)
        q = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE)
        k = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE)
        v = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE)
        sm_scale = 0.5
        tri_out = attention(q, k, v, causal, sm_scale).half()
        ref_out = reference_attention(q, k, v, causal, sm_scale).half()
        torch.testing.assert_close(tri_out, ref_out, atol=3e-2, rtol=0)
