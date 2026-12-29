# Test — MXFP4 + AIU matmul (reshape variant)
# Extracted from triton/python/test/unit/ppu/perf/03-matrix-multiplication-mxfp4-aiu.py
# 历史来源：ppu_open_source/triton，branch ppu_dev
# Commit: 7d55ea282d0cb5d24a901aa83ef58577fd29d291
# Licensed under the MIT license.
# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可来源并去内部端点；保留原三项、FP32参考和容差，未执行。
import math
import pytest
import torch
import triton
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import block_scale_fp4_matmul_reshape_aiu

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def fp8e8m0_to_float32(scale_tensor):
    """把 scale 字节解释为 2^(val-127)，保留原参考。"""
    raw = scale_tensor.view(torch.uint8).to(torch.int32)
    return (2.0**(raw.float() - 127.0))


def flatten_scale(scale_5d):
    """5D scale 转 [dim,K//32]，对应 kernel 的 trans/reshape。"""
    return scale_5d.permute(0, 3, 2, 1, 4).contiguous().view(scale_5d.shape[0] * 4 * 32, scale_5d.shape[1] * 4)


def matmul_mxfp4_aiu_reshape(a, b, M, N, K, a_scale, b_scale, VEC_SIZE, pack_along_k):
    """保留固定调度，仅覆盖 USE_2D_SCALE_LOAD=False 分支。"""
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 128
    GROUP_SIZE_M = 8
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), )
    block_scale_fp4_matmul_reshape_aiu[grid](
        a,
        b,
        c,
        a_scale,
        b_scale,
        M,
        N,
        K,
        a_scale.stride(0),
        a_scale.stride(1),
        a_scale.stride(2),
        a_scale.stride(3),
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
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_stages=3,
        PACK_ALONG_K=pack_along_k,
        USE_2D_SCALE_LOAD=False,
        num_warps=4,
    )
    return c


CONFIGS_RESHAPE = [
    (512, 512, 512),
    (1024, 1024, 1024),
    (256, 256, 256),
]


class TestMatmulMXFP4AIUReshape:

    @pytest.mark.parametrize("M,N,K", CONFIGS_RESHAPE)
    def test_correctness(self, M, N, K):
        torch.manual_seed(42)
        VEC_SIZE = 32
        pack_along_k = True
        packing_dim = 1 if pack_along_k else 0

        ceildiv = lambda a, b: math.ceil(a / b)

        a_mxfp4 = MXFP4Tensor(size=(M, K), device=DEVICE).random()
        a = a_mxfp4.to_packed_tensor(dim=packing_dim)
        b_mxfp4 = MXFP4Tensor(size=(N, K), device=DEVICE).random()
        b = b_mxfp4.to_packed_tensor(dim=packing_dim).T

        a_size = (ceildiv(M, 128), ceildiv(K, 128), 32, 4, 4)
        b_size = (ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4)
        a_scale = MXScaleTensor(torch.rand(a_size, device=DEVICE)).data
        b_scale = MXScaleTensor(torch.rand(b_size, device=DEVICE)).data

        triton_output = matmul_mxfp4_aiu_reshape(a, b, M, N, K, a_scale, b_scale, VEC_SIZE, pack_along_k)

        a_scale_f32 = flatten_scale(fp8e8m0_to_float32(a_scale))[:M]
        b_scale_f32 = flatten_scale(fp8e8m0_to_float32(b_scale))[:N]
        a_scale_f32 = a_scale_f32.repeat_interleave(32, dim=1)
        b_scale_f32 = b_scale_f32.repeat_interleave(32, dim=1)
        b_scale_f32 = b_scale_f32.T.contiguous()

        a_ref = a_mxfp4.to(torch.float32) * a_scale_f32
        b_ref = b_mxfp4.to(torch.float32).T * b_scale_f32
        # 独立 Torch FP32 解码和缩放参考。
        torch_output = torch.matmul(a_ref, b_ref).to(torch.float32)

        torch.testing.assert_close(triton_output, torch_output, atol=1e-1, rtol=2e-2)
