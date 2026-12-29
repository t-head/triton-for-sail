# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/masked_compaction_triton_triton_kernels/test.py
# Torch 参考适配对照 triton-lang/triton @ a1afb13b3be67593717bad636d18d5ac70ecd857
# 的 python/triton_kernels/triton_kernels/compaction.py，不冒称历史适配 SHA。
# Triton MIT 全文见 ../licenses/Triton-Tutorial-MIT.txt；内部新增测试另适用根 MIT。
# 修改通知：补具体归属和固定来源，修正参考说明；保留全部执行正文与零容差。
"""Masked Compaction 的 Torch bit 展开/gather/stable argsort 参考测试。

参考不调用 kernel；本地适配增加1D bitmask 处理并用 where 填 sentinel。
七项调用完整本地 wrapper，全部 K 为2的幂，包含 int64 index 与 fp16 values。
indices 用 randint，允许重复，不同于 bench 的唯一排列；bitmask 随机范围
不覆盖全部32位模式。不证明非2的幂 K、任意布局或调度安全。
保留顶层设备查询，不保证 CPU 可导入；未运行测试，不追加 skip/xfail/rerun。
"""
import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入并显式同名导出 kernel，保留原导入及路径初始化顺序。
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from source import _masked_compaction as _masked_compaction, compaction

DEVICE = triton.runtime.driver.active.get_active_torch_device()


# 展开 bitmask 后 gather，再 stable argsort 左压缩；不是简单 masked_select。
def compaction_torch(yv, yi, bitmask, sentinel=-1):
    if bitmask.dim() == 1:
        bitmask = bitmask.unsqueeze(-1)
    B, K = yi.shape
    n_words = bitmask.shape[1]
    device = yi.device
    w = (1 << torch.arange(32, device=device, dtype=bitmask.dtype))
    bits = (bitmask.unsqueeze(-1) & w) != 0
    mask = bits.reshape(B, n_words * 32)
    keep = mask.gather(1, yi.long())
    order = (~keep).to(torch.int).argsort(dim=1, stable=True)
    yi_sorted = yi.gather(1, order)
    yv_sorted = yv.gather(1, order)
    keep_sorted = keep.gather(1, order)
    yi_sorted = torch.where(keep_sorted, yi_sorted,
                            torch.tensor(sentinel, device=device, dtype=yi.dtype))
    yv_sorted = torch.where(keep_sorted, yv_sorted,
                            torch.tensor(sentinel, device=device, dtype=yv.dtype))
    return yv_sorted, yi_sorted


def _make_inputs(B, K, n_words=1, dtype_v=torch.float32,
                 dtype_i=torch.int32, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    yv = torch.randn(B, K, generator=g, device=DEVICE).to(dtype_v)
    yi = torch.randint(0, n_words * 32, (B, K), generator=g,
                       dtype=dtype_i, device=DEVICE)
    bitmask = torch.randint(0, 2 ** 31 - 1, (B, n_words), generator=g,
                            dtype=torch.int32, device=DEVICE)
    if n_words == 1:
        bitmask = bitmask.squeeze(-1)
    return yv, yi, bitmask


CONFIGS = [
    (64, 8, 1, torch.float32, torch.int32),
    (128, 16, 1, torch.float32, torch.int32),
    (64, 32, 1, torch.float32, torch.int32),
    (32, 16, 4, torch.float32, torch.int32),
    (32, 8, 1, torch.float32, torch.int64),
    (32, 8, 1, torch.float16, torch.int32),
    (4096, 8, 1, torch.float32, torch.int32),
]


class TestMaskedCompaction:
    @pytest.mark.parametrize("B,K,n_words,dtype_v,dtype_i", CONFIGS)
    def test_compaction(self, B, K, n_words, dtype_v, dtype_i):
        yv, yi, bitmask = _make_inputs(B, K, n_words,
                                       dtype_v=dtype_v, dtype_i=dtype_i)
        out_v, out_i = compaction(yv, yi, bitmask, sentinel=-1)
        ref_v, ref_i = compaction_torch(yv, yi, bitmask, sentinel=-1)
        torch.testing.assert_close(out_v, ref_v, atol=0, rtol=0)
        torch.testing.assert_close(out_i, ref_i, atol=0, rtol=0)
