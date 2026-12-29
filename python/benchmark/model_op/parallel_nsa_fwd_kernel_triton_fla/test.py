# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# FLA 选块/launch 适配另适用 MIT；公开贡献者：https://github.com/fla-org/flash-linear-attention/graphs/contributors
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/parallel_nsa_fwd_kernel_triton_fla/test.py
# 固定公开对照：fla-org/flash-linear-attention @ 15bab370c7bf372feee445a81dc30f9ca7454786
# 适配对照路径：benchmarks/ops/registry.py、fla/ops/nsa/parallel.py；测试范围对照 tests/ops/test_nsa.py。
# 原 Apache SPDX 保留，全文见 ../licenses/Apache-2.0.txt；FLA 部分的 MIT 见 ../licenses/flash-linear-attention-MIT.txt。
# 内部新增独立 Torch 参考/测试已获公开授权，新增部分另适用 ../../../../LICENSE。
# 修改通知：补固定来源及具体许可归属，删除历史设备观测、测试演进和失效行号，中文化说明。
# 删除未经核实的公开容差归属，但保留本地原数值、全部执行正文、三个 CUDA skipif 与 sys.exit 入口。
# 未执行验证，未验收为 CI 实例；顶层 DEVICE 查询可能在 skip 生效前失败，不保证 CPU 可导入。
"""NSA 选块 causal attention forward 的固定测试，不是完整 NSA 或 backward 验收。

独立 dense Torch 参考返回 o、自然对数 lse 和有效行标记；FP32 参考不逐位等于内核的
低精度 q 预缩放及概率转换。四组 shape ×两 dtype、五组 BV 和一组 BK 共14项为静态推导。
BV 比较复用同一内核，阈值5e-3不是 exact equality 或任意调度正确性证明。
不追加公开测试的 varlen、decode、compression、backward 或环境 skip 条件。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch
import triton

from source import parallel_nsa_fwd_kernel

TARGET_KERNEL = "parallel_nsa_fwd_kernel"

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def _reference(q, k, v, block_indices, BS, scale):
    """独立 dense block-sparse causal 参考，返回 o、自然对数 lse 和 validity mask。

    构造 [B,T,HQ,T] score，因此固定测试仅使用较小 T；负 block ID 不匹配任何 key。
    无有效 causal key 的行被 validity mask 排除，不能据此声明内核支持空选择。
    """
    B, T, HQ, _ = q.shape
    G = HQ // k.shape[2]
    j = torch.arange(T, device=q.device)
    sel = ((j // BS).view(1, 1, 1, 1, T) == block_indices.unsqueeze(-1)).any(dim=3)
    mask = sel.repeat_interleave(G, dim=2) & (j.view(1, 1, 1, T) <= j.view(1, T, 1, 1))

    ke = k.repeat_interleave(G, dim=2).float()
    ve = v.repeat_interleave(G, dim=2).float()
    s = torch.einsum("bthd,bjhd->bthj", q.float(), ke) * scale
    s = s.masked_fill(~mask, float("-inf"))
    m = s.amax(-1, keepdim=True)
    finite = torch.isfinite(m)
    m = torch.where(finite, m, torch.zeros_like(m))
    ex = torch.exp(s - m)
    den = ex.sum(-1, keepdim=True)
    o = torch.einsum("bthj,bjhv->bthv", ex / den, ve)
    return o, m.squeeze(-1) + torch.log(den.squeeze(-1)), finite.squeeze(-1)


def _build_block_indices(B, T, H, S, BS, device):
    """复用 FLA registry 的 causal random top-S，-1 填充后排序及连续化。"""
    NB = triton.cdiv(T, BS)
    valid = (torch.arange(NB, device=device)[None, None, None, :] <= (torch.arange(T, device=device) // BS)[None, :,
                                                                                                            None, None])
    scores = torch.rand(B, T, H, NB, device=device).masked_fill(~valid, float("-inf"))
    topv, topi = scores.topk(min(S, NB), dim=-1)
    return (topi.masked_fill(topv == float("-inf"), -1).sort(-1)[0].to(torch.long).contiguous())


def _launch(q, k, v, block_indices, BS, BK, BV):
    """保留本地单 launch 适配及输出分配，不是完整公开 wrapper/dispatch。"""
    B, T, HQ, K = q.shape
    H, V = k.shape[2], v.shape[-1]
    G, S = HQ // H, block_indices.shape[-1]
    o = torch.zeros(B, T, HQ, V, device=q.device, dtype=q.dtype)
    lse = torch.zeros(B, T, HQ, device=q.device, dtype=torch.float32)
    parallel_nsa_fwd_kernel[(T, triton.cdiv(V, BV), B * H)](q, k, v, o, lse, K**-0.5, block_indices, S, None, None,
                                                            None, T, T, H=H, HQ=HQ, G=G, K=K, V=V, S=S, BS=BS, BK=BK,
                                                            BV=BV, IS_VARLEN=False, USE_BLOCK_COUNTS=False, num_warps=4,
                                                            num_stages=2)
    return o, lse


def _inputs(B, T, H, HQ, K, V, S, BS, dtype, seed=0):
    torch.manual_seed(seed)
    r = lambda *s_: (torch.randn(*s_, device=DEVICE, dtype=dtype) * 0.3).contiguous()
    return (r(B, T, HQ, K), r(B, T, H, K), r(B, T, H, V), _build_block_indices(B, T, H, S, BS, DEVICE))


# G=HQ//H 均至少16；dense 参考限制 T，不扩展到 benchmark 大 shape。
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("B,T,H,HQ,K,V,S,BS",
                         [(1, 128, 1, 16, 64, 64, 4, 32),  # G=16，对齐 head dimension。
                          (2, 128, 2, 32, 64, 64, 4, 32),  # G=16、H=2，覆盖 grid 的 B*H 维度。
                          (1, 128, 1, 16, 60, 60, 4, 32),  # K/V=60，通过 BK/BV padding 和 boundary_check。
                          (1, 256, 1, 32, 64, 64, 8, 64),  # BS=64，每 query 可选更多 block。
                          ])
def test_matches_reference(B, T, H, HQ, K, V, S, BS, dtype):
    q, k, v, bi = _inputs(B, T, H, HQ, K, V, S, BS, dtype)
    BK = min(256, triton.next_power_of_2(K))
    BV = min(256, triton.next_power_of_2(V))
    o, lse = _launch(q, k, v, bi, BS, BK, BV)
    o_ref, lse_ref, valid = _reference(q, k, v, bi, BS, K**-0.5)

    # 保留固定 MR 原容差；公开 assert_close ratio 不等于这里的 Torch allclose 协议。
    atol = 6e-2 if dtype is torch.bfloat16 else 3e-2
    assert torch.allclose(o.float()[valid], o_ref[valid], atol=atol, rtol=1e-2), \
        f"o max abs diff {(o.float() - o_ref)[valid].abs().max().item():.4e}"
    # lse 为 FP32，保留原 atol/rtol，不以 dtype 一致声称跨实现逐位相同。
    assert torch.allclose(lse[valid], lse_ref[valid], atol=1e-2, rtol=1e-3), \
        f"lse max abs diff {(lse - lse_ref)[valid].abs().max().item():.4e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("BV", [16, 32, 64, 128, 256])
def test_bv_partitions_v_exactly(BV):
    """保留原函数名；比较同一内核的 BV 分区结果，不是逐位一致或独立数学证明。

    o 各 program 写不同 V 切片；lse 地址相同，重复写表达式不依赖 i_v，
    但这不是无竞争证明。保留原相对差阈值，不扩大为任意 BV 或 backward 保证。
    """
    B, T, H, HQ, K, V, S, BS = 1, 128, 1, 16, 128, 128, 4, 32
    q, k, v, bi = _inputs(B, T, H, HQ, K, V, S, BS, torch.bfloat16)
    o_ref, lse_ref = _launch(q, k, v, bi, BS, BK=128, BV=128)  # 本地固定同内核基线。
    o, lse = _launch(q, k, v, bi, BS, BK=128, BV=BV)

    rel_o = ((o.float() - o_ref.float()).abs().max() / o_ref.float().abs().max().clamp_min(1e-30)).item()
    rel_l = ((lse - lse_ref).abs().max() / lse_ref.abs().max().clamp_min(1e-30)).item()
    # 保留固定原5e-3阈值，删除历史设备结果；不是 exact equality。
    assert rel_o < 5e-3, f"BV={BV} (NV={triton.cdiv(V, BV)}) moved o by {rel_o:.3e}"
    assert rel_l < 5e-3, f"BV={BV} (NV={triton.cdiv(V, BV)}) moved lse by {rel_l:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bk_must_cover_k():
    """固定内核没有 K 分块循环；小 BK 只计算部分 head dimension。

    公开 wrapper 的 NK==1 检查由设备 cap 分支决定，不等于固定全设备最大维度256保证。
    保留本地 K=128/BK=64 的差异检查及完整 BK 先匹配参考的前置断言。
    """
    B, T, H, HQ, K, V, S, BS = 1, 128, 1, 16, 128, 128, 4, 32
    q, k, v, bi = _inputs(B, T, H, HQ, K, V, S, BS, torch.bfloat16)
    o_full, _ = _launch(q, k, v, bi, BS, BK=128, BV=128)
    o_half, _ = _launch(q, k, v, bi, BS, BK=64, BV=128)
    o_ref, _, valid = _reference(q, k, v, bi, BS, K**-0.5)

    assert torch.allclose(o_full.float()[valid], o_ref[valid], atol=6e-2, rtol=1e-2), \
        "BK == K should be correct; the rest of this test means nothing otherwise"
    rel = ((o_half.float() - o_full.float()).abs().max() / o_full.float().abs().max().clamp_min(1e-30)).item()
    assert rel > 1e-2, \
        (f"BK=64 at K=128 should change o; got {rel:.3e}. If it no longer does, the kernel "
         f"gained a k-block loop and BK may be a real tiling axis")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
