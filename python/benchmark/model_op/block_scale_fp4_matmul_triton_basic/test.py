# Test — MXFP4 block-scaled matmul (flat-scale variant)
# Extracted from triton/python/test/unit/ppu/perf/03-matrix-multiplication-mxfp4.py
# 历史来源：ppu_open_source/triton，branch ppu_dev
# Commit: 7d55ea282d0cb5d24a901aa83ef58577fd29d291
# Licensed under the MIT license.
# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可来源并去内部端点；保留三项、FP32参考和原容差，未执行。
# 本地 lint 兼容修改：显式同名导出 math 并拆分导入；原导入及路径初始化顺序不变。
import math as math
import pytest
import torch
import triton
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import block_scale_fp4_matmul

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def matmul_mxfp4_flat(a, b, M, N, K, a_scale, b_scale, VEC_SIZE, pack_along_k):
    """保留完整 wrapper 和固定调度，不覆盖任意尾块或布局。"""
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 128
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    stride_scale = (K + VEC_SIZE - 1) // VEC_SIZE
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), )
    block_scale_fp4_matmul[grid](
        a,
        b,
        c,
        a_scale,
        b_scale,
        M,
        N,
        K,
        stride_scale,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        VEC_SIZE=VEC_SIZE,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_stages=3,
        PACK_ALONG_K=pack_along_k,
        num_warps=4,
    )
    return c


# 这里只测试整块维度，VEC_SIZE=32 不代表任意32倍数可安全运行。
CONFIGS_FLAT = [
    (512, 512, 512),
    (1024, 1024, 1024),
    (256, 256, 256),
]


class TestMatmulMXFP4Flat:

    @pytest.mark.parametrize("M,N,K", CONFIGS_FLAT)
    def test_correctness(self, M, N, K):
        torch.manual_seed(42)
        VEC_SIZE = 32
        pack_along_k = True
        packing_dim = 1 if pack_along_k else 0

        a_mxfp4 = MXFP4Tensor(size=(M, K), device=DEVICE).random()
        a = a_mxfp4.to_packed_tensor(dim=packing_dim)
        b_mxfp4 = MXFP4Tensor(size=(N, K), device=DEVICE).random()
        b = b_mxfp4.to_packed_tensor(dim=packing_dim).T
        b_ref = b_mxfp4.to(torch.float32).T

        a_size = (M, (K + VEC_SIZE - 1) // VEC_SIZE)
        b_size = (N, (K + VEC_SIZE - 1) // VEC_SIZE)
        a_scale_raw = torch.rand(a_size, device=DEVICE)
        b_scale_raw = torch.rand(b_size, device=DEVICE)
        a_scale_ref = MXScaleTensor(a_scale_raw)
        b_scale_ref = MXScaleTensor(b_scale_raw)
        a_scale = a_scale_ref.data
        b_scale = b_scale_ref.data

        a_scale_f32 = a_scale_ref.to(torch.float32).repeat_interleave(VEC_SIZE, dim=1)[:M, :K]
        b_scale_f32 = b_scale_ref.to(torch.float32).repeat_interleave(VEC_SIZE, dim=1).T.contiguous()[:K, :N]

        triton_output = matmul_mxfp4_flat(a, b, M, N, K, a_scale, b_scale, VEC_SIZE, pack_along_k)
        # 独立 Torch FP32 解码和缩放参考。
        torch_output = torch.matmul(a_mxfp4.to(torch.float32) * a_scale_f32, b_ref * b_scale_f32)

        torch.testing.assert_close(triton_output, torch_output, atol=1e-1, rtol=2e-2)
