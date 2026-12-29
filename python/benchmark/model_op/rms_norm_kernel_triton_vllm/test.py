# 修改说明：仅增加来源/许可说明；保留固定 MR 测试正文。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c
# 许可全文：../licenses/Apache-2.0.txt
# 本地 lint 兼容修改：拆分导入；非模块 docstring 的说明改为注释，路径初始化顺序不变。
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(__file__))
# SPDX-License-Identifier: Apache-2.0
# Correctness tests for batch-invariant RMS Normalization.

import pytest
import torch
import triton

from source import rms_norm

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "_rms_norm_kernel"


def reference_rms_norm(x, weight, eps=1e-6):
    """PyTorch reference for RMS norm."""
    x_fp32 = x.float()
    rms = torch.sqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((x_fp32 / rms) * weight.float()).to(x.dtype)


@pytest.mark.parametrize("rows,hidden", [
    (1, 128),
    (4, 256),
    (16, 1024),
    (32, 2048),
    (64, 4096),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm(rows, hidden, dtype):
    torch.manual_seed(42)
    x = torch.randn(rows, hidden, device=DEVICE, dtype=dtype)
    weight = torch.randn(hidden, device=DEVICE, dtype=dtype)

    out = rms_norm(x, weight)
    ref = reference_rms_norm(x, weight)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_3d(dtype):
    """Test RMS norm with a 3D input (batch, seq, hidden)."""
    torch.manual_seed(42)
    x = torch.randn(2, 8, 256, device=DEVICE, dtype=dtype)
    weight = torch.randn(256, device=DEVICE, dtype=dtype)

    out = rms_norm(x, weight)
    ref = reference_rms_norm(x, weight)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
