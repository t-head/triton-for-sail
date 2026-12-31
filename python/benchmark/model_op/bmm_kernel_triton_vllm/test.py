# 修改说明：仅增加固定 MR 来源与许可路径，保留测试正文。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c
# 许可全文：../licenses/Apache-2.0.txt；本实例未验收为 CI 默认实例。
# 本地 lint 兼容修改：拆分导入；非模块 docstring 的说明改为注释，路径初始化顺序不变。
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(__file__))
# SPDX-License-Identifier: Apache-2.0
# Correctness tests for batch-invariant BMM.

import pytest
import torch
import triton

from source import bmm_batch_invariant

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "bmm_kernel"


@pytest.mark.parametrize("B,M,N,K", [(2, 128, 128, 128), (4, 64, 256, 64), (1, 256, 128, 512), (8, 32, 32, 32),
                                     (3, 17, 33, 65),  # non-power-of-2
                                     ])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bmm(B, M, N, K, dtype):
    torch.manual_seed(42)
    a = torch.randn(B, M, K, device=DEVICE, dtype=dtype)
    b = torch.randn(B, K, N, device=DEVICE, dtype=dtype)

    out = bmm_batch_invariant(a, b)
    ref = torch.bmm(a.float(), b.float()).to(dtype)

    torch.testing.assert_close(out, ref, rtol=1e-1, atol=1e-1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
