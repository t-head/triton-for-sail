# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 内部新增 wrapper/测试已获公开授权，完整许可：../../../../LICENSE。
# Triton kernel 版权与完整许可见 source.py、../licenses/Triton-Tutorial-MIT.txt。
# 修改：仅补来源、许可与范围说明；保留原四shape/三分支/FP8 skip及容差。
# 本测试 BM128/BN128/BK32 不替代独立 CI 的2048³/BM128/BN256/BK64配置。
# 顶层设备查询保留，不保证 CPU 可导入；未执行验证。
import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import matmul_kernel

TARGET_KERNEL = "matmul_kernel"

DEVICE = triton.runtime.driver.active.get_active_torch_device()
TORCH_HAS_FP8 = hasattr(torch, "float8_e5m2")


def matmul(a, b, activation=""):
    """分配 fp16 输出并直接启动原 kernel。"""
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']) * triton.cdiv(N, meta['BLOCK_SIZE_N']), )
    matmul_kernel[grid](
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


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def is_ppu():
    return triton.runtime.driver.active.get_current_target().backend == "ppu"


CONFIGS = [
    (512, 512, 512),
    (1024, 1024, 1024),
    (128, 256, 64),
    (256, 128, 512),
]


class TestMatmul:

    @pytest.mark.parametrize("M,N,K", CONFIGS)
    def test_fp16(self, M, N, K):
        torch.manual_seed(42)
        a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
        b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
        result = matmul(a, b)
        # 独立 Torch GEMM 参考。
        expected = torch.matmul(a, b)
        torch.testing.assert_close(result, expected, atol=8e-2, rtol=0)

    @pytest.mark.parametrize("M,N,K", CONFIGS)
    def test_leaky_relu(self, M, N, K):
        torch.manual_seed(42)
        a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
        b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
        result = matmul(a, b, activation="leaky_relu")
        expected = torch.matmul(a, b)
        expected = torch.where(expected >= 0, expected, 0.01 * expected)
        torch.testing.assert_close(result, expected, atol=8e-2, rtol=0)

    @pytest.mark.skipif(not TORCH_HAS_FP8 or not (is_cuda() or is_ppu()), reason="FP8 not supported")
    @pytest.mark.parametrize("M,N,K", CONFIGS)
    def test_fp8(self, M, N, K):
        torch.manual_seed(42)
        a = torch.randn((M, K), device=DEVICE, dtype=torch.float16).to(torch.float8_e5m2)
        b = torch.randn((N, K), device=DEVICE, dtype=torch.float16).T.to(torch.float8_e5m2)
        result = matmul(a, b)
        expected = torch.matmul(a.to(torch.float16), b.to(torch.float16))
        torch.testing.assert_close(result, expected, atol=0.25, rtol=0)
