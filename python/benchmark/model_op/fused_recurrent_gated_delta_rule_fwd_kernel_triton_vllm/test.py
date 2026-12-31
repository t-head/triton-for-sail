# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm/test.py
# 内部新增独立 Torch 参考测试已获公开授权，适用仓库根 MIT LICENSE。
# 被测 source 的 vLLM Apache 与 FLA MIT 版权/复制归属另见 source.py，不改变其许可。
# 修改通知：仅增加固定来源、许可和范围说明；保留固定 MR 测试正文、六项参数及原容差。
# 三 shape ×fp32/bf16，seed=42；预归一化 k、FP32 g/beta/非零初始 state，非原地输出。
# Torch FP32 recurrent 参考独立计算，仅比较 o，不比较 final_state；第二 shape 覆盖 HV>H。
# 不覆盖 varlen、continuous batching、spec decoding、原地 state、缺省 state、beta-vector、
# kernel 内 QK L2、tiling override 或 benchmark 大 shape；两 dtype 原 atol=rtol=2e-2 未放宽。
# 末尾 pytest.main 是固定原测试已有入口，不是本次新增；未执行，不追加 skip/xfail/rerun。
"""FLA/vLLM recurrent Gated Delta 固定 MR 测试，收录不表示已经验证。"""
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import pytest
import torch
import torch.nn.functional as F
from source import fused_recurrent_gated_delta_rule


def reference_recurrent(q, k, v, g, beta, scale, h0):
    """逐 token recurrent 参考；h0 形状为 [B,HV,V,K]。"""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    h = h0.clone().float()
    out = torch.zeros(B, T, HV, V, device=q.device, dtype=torch.float32)
    for b_idx in range(B):
        for hv in range(HV):
            ih = hv // (HV // H)
            for t in range(T):
                qt = q[b_idx, t, ih].float() * scale
                kt = k[b_idx, t, ih].float()
                vt = v[b_idx, t, hv].float()
                gt = g[b_idx, t, hv].float()
                bt = beta[b_idx, t, hv].float()
                h[b_idx, hv] *= torch.exp(gt)
                delta = vt - (h[b_idx, hv] * kt).sum(dim=-1)
                delta *= bt
                h[b_idx, hv] += delta.unsqueeze(-1) * kt.unsqueeze(0)
                out[b_idx, t, hv] = (h[b_idx, hv] * qt).sum(dim=-1)
    return out


@pytest.mark.parametrize("B,T,H,HV,K,V", [
    (1, 4, 2, 2, 16, 8),
    (2, 2, 2, 4, 16, 8),
    (1, 8, 4, 4, 32, 32),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_recurrent(B, T, H, HV, K, V, dtype):
    torch.manual_seed(42)
    device = "cuda"
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k_t = F.normalize(torch.randn(B, T, H, K, device=device, dtype=dtype), p=2, dim=-1)
    v_t = torch.randn(B, T, HV, V, device=device, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32))
    beta_t = torch.sigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32))
    # 保留 kernel 的逐 token state 布局：序列 b 的初始 state 位于 b*T 行。
    h0_seq = torch.randn(B, HV, V, K, device=device, dtype=torch.float32) * 0.01
    h0_flat = torch.zeros(B * T, HV, V, K, device=device, dtype=torch.float32)
    for b_idx in range(B):
        h0_flat[b_idx * T] = h0_seq[b_idx]
    scale = K**-0.5

    o, _ = fused_recurrent_gated_delta_rule(
        q,
        k_t,
        v_t,
        g,
        beta_t,
        scale=scale,
        initial_state=h0_flat.clone(),
        inplace_final_state=False,
    )
    o_ref = reference_recurrent(q, k_t, v_t, g, beta_t, scale, h0_seq)
    torch.testing.assert_close(o.float(), o_ref.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
