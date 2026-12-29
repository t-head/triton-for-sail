# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补归属及范围说明；保留四项、Torch参考和原容差，未执行。
import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import matmul_kernel_descriptor_persistent

TARGET_KERNEL = "matmul_kernel_descriptor_persistent"

DEVICE = triton.runtime.driver.active.get_active_torch_device()

CONFIGS = [
    (512, 512, 512),
    (1024, 1024, 1024),
    (128, 256, 64),
    (256, 128, 512),
]


def _alloc_fn(size, align, stream):
    return torch.empty(size, dtype=torch.int8, device=DEVICE)


triton.set_allocator(_alloc_fn)


def matmul_descriptor_persistent(a, b, warp_specialize=False):
    """B为[N,K]连续布局；固定128/128/64、group8，grid为NUM_SMS。"""
    M, K = a.shape
    N, K2 = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 128
    BLOCK_SIZE_K = 64
    GROUP_SIZE_M = 8
    NUM_SMS = torch.cuda.get_device_properties(a.device).multi_processor_count

    grid = (NUM_SMS, )
    matmul_kernel_descriptor_persistent[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        EPILOGUE_SUBTILE=False,
        NUM_SMS=NUM_SMS,
        WARP_SPECIALIZE=warp_specialize,
        FLATTEN=True,
    )
    return c


class TestMatmulDescriptorPersistent:

    @pytest.mark.parametrize("M,N,K", CONFIGS)
    def test_fp16(self, M, N, K):
        torch.manual_seed(42)
        a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
        b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
        b = b.T.contiguous()
        result = matmul_descriptor_persistent(a, b, warp_specialize=False)
        # 独立Torch GEMM参考，不覆盖WS/subtile/flatten=False或benchmark大shape。
        expected = torch.matmul(a, b.T)
        torch.testing.assert_close(result, expected.to(torch.float16), atol=8e-2, rtol=0)
