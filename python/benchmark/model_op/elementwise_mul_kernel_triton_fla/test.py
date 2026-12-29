# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/elementwise_mul_kernel_triton_fla/test.py。
# 修改说明：仅增加固定来源、公开授权与许可路径；保留测试正文和容差，不表示已执行。
# 本测试为已获公开授权的内部新增代码，适用仓库根 MIT LICENSE。
# 所测内核的 FLA MIT 与适用 Liger BSD-2-Clause 归属见 source.py 及 ../licenses/。
"""Test for elementwise_mul_kernel (in-place scalar multiply).

Tests that elementwise_mul_kernel correctly multiplies a flat tensor by a scalar
in-place, matching PyTorch reference x * g.item().
"""

import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import elementwise_mul_kernel, MAX_FUSED_SIZE, STATIC_WARPS

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "elementwise_mul_kernel"


@pytest.mark.parametrize("N,H", [
    (1024, 1024),
    (4096, 4096),
    (65536, 4096),
    (1048576, 4096),
    (1048576, 8192),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_elementwise_mul_basic(N, H, dtype):
    """Test elementwise_mul_kernel against PyTorch reference."""
    torch.manual_seed(42)
    x = torch.randn(N, device=DEVICE, dtype=dtype)
    g = torch.tensor(0.5, device=DEVICE, dtype=torch.float32)
    x_ref = x.clone()

    B = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))
    grid = (triton.cdiv(N, B), )
    elementwise_mul_kernel[grid](x=x, g=g, N=N, B=B, num_warps=STATIC_WARPS)

    x_ref = x_ref * g.item()
    torch.testing.assert_close(x, x_ref.to(dtype), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("N,H", [
    (1024, 1024),
    (65536, 4096),
])
@pytest.mark.parametrize("g_val", [0.0, 1.0, -1.0, 2.5])
def test_elementwise_mul_scalar_values(N, H, g_val):
    """Test with different scalar values including edge cases."""
    torch.manual_seed(42)
    x = torch.randn(N, device=DEVICE, dtype=torch.float32)
    g = torch.tensor(g_val, device=DEVICE, dtype=torch.float32)
    x_ref = x.clone()

    B = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))
    grid = (triton.cdiv(N, B), )
    elementwise_mul_kernel[grid](x=x, g=g, N=N, B=B, num_warps=STATIC_WARPS)

    x_ref = x_ref * g_val
    torch.testing.assert_close(x, x_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("N,H", [
    (4096, 1024),
    (32768, 4096),
])
def test_elementwise_mul_non_power2(N, H):
    """Test with N not aligned to B (tail handling)."""
    torch.manual_seed(42)
    N = N + 7
    x = torch.randn(N, device=DEVICE, dtype=torch.float32)
    g = torch.tensor(0.5, device=DEVICE, dtype=torch.float32)
    x_ref = x.clone()

    B = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))
    grid = (triton.cdiv(N, B), )
    elementwise_mul_kernel[grid](x=x, g=g, N=N, B=B, num_warps=STATIC_WARPS)

    x_ref = x_ref * g.item()
    torch.testing.assert_close(x, x_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("N,H", [
    (1024, 64),
    (4096, 128),
    (65536, 256),
])
def test_elementwise_mul_small_H(N, H):
    """Test with small H (B < MAX_FUSED_SIZE)."""
    torch.manual_seed(42)
    x = torch.randn(N, device=DEVICE, dtype=torch.float32)
    g = torch.tensor(0.5, device=DEVICE, dtype=torch.float32)
    x_ref = x.clone()

    B = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))
    grid = (triton.cdiv(N, B), )
    elementwise_mul_kernel[grid](x=x, g=g, N=N, B=B, num_warps=STATIC_WARPS)

    x_ref = x_ref * g.item()
    torch.testing.assert_close(x, x_ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
