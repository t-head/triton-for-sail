# 修改说明：仅增加固定 MR 来源与许可路径，保留测试正文。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c
# 许可全文：../licenses/Apache-2.0.txt；本实例未验收为 CI 默认实例。
# 本地 lint 兼容修改：拆分导入；非模块 docstring 的说明改为注释，路径初始化顺序不变。
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(__file__))
# SPDX-License-Identifier: Apache-2.0
# Correctness tests for batch-invariant Mean reduction Triton kernel.

import pytest
import torch
import triton

from source import mean_dim

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "mean_kernel"


@pytest.mark.parametrize("shape,dim", [
    ((16, 128), 0),
    ((16, 128), 1),
    ((16, 128), -1),
    ((4, 8, 16), 0),
    ((4, 8, 16), 1),
    ((4, 8, 16), 2),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mean(shape, dim, dtype):
    torch.manual_seed(42)
    x = torch.randn(shape, device=DEVICE, dtype=dtype)

    out = mean_dim(x, dim=dim)
    ref = x.float().mean(dim=dim).to(dtype)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("shape,dim", [
    ((16, 128), 0),
    ((16, 128), 1),
    ((4, 8, 16), 1),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mean_keepdim(shape, dim, dtype):
    torch.manual_seed(42)
    x = torch.randn(shape, device=DEVICE, dtype=dtype)

    out = mean_dim(x, dim=dim, keepdim=True)
    ref = x.float().mean(dim=dim, keepdim=True).to(dtype)

    assert out.shape == ref.shape, f"Shape mismatch: {out.shape} vs {ref.shape}"
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
