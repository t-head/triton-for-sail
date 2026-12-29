# Test — AIU-accelerated FP16 matmul
# Extracted from triton/python/test/unit/ppu/perf/03-matrix-multiplication-aiu.py
# 历史来源：ppu_open_source/triton，branch ppu_dev
# Commit: 7d55ea282d0cb5d24a901aa83ef58577fd29d291
# Licensed under the MIT license.
# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可来源、移除内部端点；保留六项测试、容差与执行正文，未执行。
import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import matmul_aiu_kernel

TARGET_KERNEL = "matmul_aiu_kernel"

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def matmul_aiu(a, b, activation=""):
    """保留分配输出的 host wrapper。"""
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']) * triton.cdiv(N, meta['BLOCK_SIZE_N']), )
    matmul_aiu_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_SIZE_M=128,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        ACTIVATION=activation,
        num_warps=4,
        num_stages=3,
    )
    return c


CONFIGS = [
    (512, 512, 512),
    (1024, 1024, 1024),
    (128, 256, 64),
]


class TestMatmulAIU:

    @pytest.mark.parametrize("M,N,K", CONFIGS)
    def test_correctness(self, M, N, K):
        torch.manual_seed(42)
        a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
        b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)

        triton_output = matmul_aiu(a, b)
        # 独立 Torch GEMM 参考。
        torch_output = torch.matmul(a, b)

        torch.testing.assert_close(triton_output, torch_output, atol=1e-2, rtol=0)

    @pytest.mark.parametrize("M,N,K", CONFIGS)
    def test_leaky_relu(self, M, N, K):
        torch.manual_seed(42)
        a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
        b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)

        triton_output = matmul_aiu(a, b, activation="leaky_relu")
        torch_output = torch.matmul(a, b)
        torch_output = torch.where(torch_output >= 0, torch_output, 0.01 * torch_output)

        torch.testing.assert_close(triton_output, torch_output, atol=1e-2, rtol=0)
