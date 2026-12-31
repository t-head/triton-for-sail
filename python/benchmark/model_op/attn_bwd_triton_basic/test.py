# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可与范围说明；保留四项、独立Torch autograd、原skip和直接main单项，未执行。
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import math
import torch
import pytest
from source import attention_bwd

TARGET_KERNEL = "_attn_bwd"
DEVICE = "cuda"
RCP_LN2 = 1.4426950408889634


def _ref_forward(q, k, v, sm_scale, causal):
    """FP32 Torch参考，返回o及base-2 LSE；不调用收录forward kernel。"""
    qk = torch.matmul(q.float(), k.float().transpose(-1, -2)) * sm_scale
    if causal:
        N = q.shape[-2]
        mask = torch.tril(torch.ones(N, N, device=q.device, dtype=torch.bool))
        qk = qk.masked_fill(~mask, float("-inf"))
    M = torch.logsumexp(qk, dim=-1) * RCP_LN2
    p = torch.softmax(qk, dim=-1)
    o = torch.matmul(p, v.float())
    return o, M


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("Z,H,N_CTX,HEAD_DIM", [(2, 4, 256, 64), (1, 2, 512, 64)])
def test_attention_bwd(causal, Z, H, N_CTX, HEAD_DIM):
    torch.manual_seed(0)
    dtype = torch.float16
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    q = torch.randn(Z, H, N_CTX, HEAD_DIM, device=DEVICE, dtype=dtype) * 0.5
    k = torch.randn(Z, H, N_CTX, HEAD_DIM, device=DEVICE, dtype=dtype) * 0.5
    v = torch.randn(Z, H, N_CTX, HEAD_DIM, device=DEVICE, dtype=dtype) * 0.5
    do = torch.randn(Z, H, N_CTX, HEAD_DIM, device=DEVICE, dtype=dtype) * 0.5
    qf = q.float().clone().requires_grad_(True)
    kf = k.float().clone().requires_grad_(True)
    vf = v.float().clone().requires_grad_(True)
    o_ref, _ = _ref_forward(qf, kf, vf, sm_scale, causal)
    o_ref.backward(do.float())
    ref_dq, ref_dk, ref_dv = qf.grad, kf.grad, vf.grad
    o, M = _ref_forward(q, k, v, sm_scale, causal)
    o = o.to(dtype)
    dq, dk, dv = attention_bwd(q, k, v, o, do, M, sm_scale, causal, HEAD_DIM)
    atol, rtol = 2e-2, 2e-2
    torch.testing.assert_close(dq.float(), ref_dq, atol=atol, rtol=rtol)
    torch.testing.assert_close(dk.float(), ref_dk, atol=atol, rtol=rtol)
    torch.testing.assert_close(dv.float(), ref_dv, atol=atol, rtol=rtol)


if __name__ == "__main__":
    test_attention_bwd(True, 2, 4, 256, 64)
    print("PASSED")
