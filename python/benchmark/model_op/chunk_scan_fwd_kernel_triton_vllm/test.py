# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/chunk_scan_fwd_kernel_triton_vllm/test.py
# 已获公开授权的内部新增测试，许可见仓库根 LICENSE。
# 被测 source 的 vLLM/Mamba Apache 版权、完整许可与作者归属另见 source.py。
# 修改通知：仅增加来源、许可和范围说明；保留测试正文、四组参数、seed=42 和原容差。
# 独立 Torch FP32 数学参考不复用 kernel；低精度 dot 输入转换不保证逐位等价。
# 现有测试只覆盖同序列两个完整等长 chunk，不传 D/z/initial_states。
# 不覆盖序列切换、短尾、大 dstate>128、override 或 benchmark 大 shape；不追加跳过标记。
import pytest
import torch
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import chunk_scan_fwd

TARGET_KERNEL = "_chunk_scan_fwd_kernel"


def reference_chunk_scan(cb, x, dt, dA_cumsum, C, states, cu_chunk_seqlens, seq_idx, D=None, z=None):
    """Naive PyTorch implementation of chunk-wise selective scan."""
    seqlen, nheads, headdim = x.shape
    nheads2, nchunks, chunk_size = dt.shape
    _, ngroups, dstate = C.shape
    out = torch.zeros_like(x, dtype=torch.float32)
    for c in range(nchunks):
        cs_start = cu_chunk_seqlens[c].item()
        cs_end = cu_chunk_seqlens[c + 1].item()
        cs_len = cs_end - cs_start
        for h in range(nheads):
            g = h // (nheads // ngroups)
            sidx = seq_idx[c].item()
            sidx_prev = seq_idx[c - 1].item() if c > 0 else -1
            if sidx != sidx_prev:
                prev_state = torch.zeros(headdim, dstate, dtype=torch.float32, device=x.device)
            else:
                prev_state = states[c - 1, h].float()
            dA_cs = dA_cumsum[h, c, :chunk_size].float()
            for m in range(min(chunk_size, cs_len)):
                C_m = C[cs_start + m, g].float()
                scale = torch.exp(dA_cs[m])
                state_val = (prev_state @ C_m) * scale
                intra = torch.zeros(headdim, dtype=torch.float32, device=x.device)
                for k in range(min(m + 1, cs_len)):
                    cb_val = cb[c, g, m, k].float()
                    decay = torch.exp(torch.clamp(dA_cs[m] - dA_cs[k], max=0.0))
                    dt_val = dt[h, c, k].float()
                    x_val = x[cs_start + k, h].float()
                    intra += cb_val * decay * dt_val * x_val
                out[cs_start + m, h] = state_val + intra
    if D is not None:
        if D.dim() == 2:
            out += x.float() * D.float().unsqueeze(0)
        else:
            out += x.float() * D.float().unsqueeze(0).unsqueeze(-1)
    if z is not None:
        z_f = z.float()
        out = out * z_f * torch.sigmoid(z_f)
    return out


class TestSSDChunkScan:

    @pytest.mark.parametrize("dtype,headdim,dstate", [
        (torch.float16, 32, 16),
        (torch.float16, 64, 64),
        (torch.bfloat16, 32, 16),
        (torch.bfloat16, 64, 64),
    ])
    def test_correctness(self, dtype, headdim, dstate):
        torch.manual_seed(42)
        device = "cuda"
        nheads, ngroups, chunk_size, nchunks = 4, 2, 16, 2
        seqlen = nchunks * chunk_size
        x = torch.randn(seqlen, nheads, headdim, device=device, dtype=dtype)
        C = torch.randn(seqlen, ngroups, dstate, device=device, dtype=dtype)
        cb = torch.randn(nchunks, ngroups, chunk_size, chunk_size, device=device, dtype=dtype)
        dt = torch.rand(nheads, nchunks, chunk_size, device=device, dtype=torch.float32) * 0.1
        A = -torch.rand(nheads, device=device, dtype=torch.float32)
        dA = dt * A.unsqueeze(1).unsqueeze(2)
        dA_cumsum = dA.cumsum(dim=-1)
        states = torch.randn(nchunks, nheads, headdim, dstate, device=device, dtype=torch.float32)
        seq_idx = torch.zeros(nchunks, device=device, dtype=torch.int64)
        cu_chunk_seqlens = torch.arange(0, seqlen + 1, chunk_size, device=device, dtype=torch.int32)
        out = torch.empty(seqlen, nheads, headdim, device=device, dtype=torch.float32)
        chunk_scan_fwd(cb, x, dt, dA_cumsum, C, states, cu_chunk_seqlens, out, seq_idx)
        ref = reference_chunk_scan(cb, x, dt, dA_cumsum, C, states, cu_chunk_seqlens, seq_idx)
        atol, rtol = (5e-2, 5e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
        torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)
