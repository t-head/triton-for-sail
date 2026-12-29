# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/topk_backward_triton_triton_kernels/test.py
# 内部新增 Torch autograd 参考/测试已获公开授权，新增部分适用仓库根 MIT。
# 索引构造适配对照公开 topk_torch，该部分保留 Triton MIT 归属：
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 公开对照：triton-lang/triton @ a1afb13b3be67593717bad636d18d5ac70ecd857
# 的 python/triton_kernels/triton_kernels/topk.py，全文见 ../licenses/Triton-Tutorial-MIT.txt。
# 修改通知：增加固定来源、归属和参考说明，中文化注释；保留执行正文及原1e-2容差。
"""Top-K backward 的固定 indices gather/可选 softmax/autograd 参考测试。

参考不调用 kernel 或 torch.topk，indices 另由 stable argsort 生成。
九项调用完整本地 wrapper，覆盖 fp32/bf16/fp16、两分支、200专家和不规则行数；
k 只为4或8，不证明任意 active k。原 seed=0、atol=rtol=1e-2 保留。
不覆盖 benchmark 大 shape 或调度 override；保留顶层设备查询，未验证 CPU 导入。
未运行测试，不追加 skip/xfail/rerun 或 pytest.main。
"""
import pytest
import torch
import triton
# 本地 lint 兼容修改：拆分导入并显式同名导出 kernel，保留原导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import _topk_backward as _topk_backward, topk_backward

DEVICE = triton.runtime.driver.active.get_active_torch_device()


# 固定提供的 indices 上 gather，再由 autograd 求梯度，不是 torch.topk 参考。
def topk_backward_torch(x, y_indx, dy_vals, k, apply_softmax=True):
    """对 gather(x,y_indx) 的可选 softmax 求 autograd；独立于 Triton kernel。"""
    n_rows, n_expts = x.shape
    x = x.detach().clone().requires_grad_(True)
    y_indx_long = y_indx.long()
    selected = torch.gather(x, 1, y_indx_long)
    if apply_softmax:
        y_vals = torch.softmax(selected.float(), dim=-1).to(x.dtype)
    else:
        y_vals = selected
    grad_x = torch.autograd.grad(y_vals, x, grad_outputs=dy_vals)[0]
    return grad_x


# 参数顺序：(n_rows,n_expts,k,apply_softmax,dtype)。
CONFIGS = [
    (32, 32, 4, True, torch.float32),
    (32, 32, 4, False, torch.float32),
    (64, 64, 8, True, torch.bfloat16),
    (128, 128, 8, True, torch.float16),
    (1, 16, 4, True, torch.float32),
    (7, 200, 8, True, torch.bfloat16),
    (256, 128, 8, False, torch.float32),
    (300, 32, 4, True, torch.float16),
    (1024, 64, 8, True, torch.bfloat16),
]


def _build_topk_indx(x, k):
    """通过每行排列生成不重复 indices，不依赖 forward kernel。"""
    indx = torch.argsort(-x, dim=1, stable=True)[:, :k]
    return indx.to(torch.int16)


class TestTopkBackward:

    @pytest.mark.parametrize("n_rows,n_expts,k,apply_softmax,dtype", CONFIGS)
    def test_topk_backward(self, n_rows, n_expts, k, apply_softmax, dtype):
        torch.manual_seed(0)
        x = torch.randn((n_rows, n_expts), dtype=torch.float32, device=DEVICE).to(dtype)
        y_indx = _build_topk_indx(x.float(), k)
        dy_vals = torch.randn((n_rows, k), dtype=torch.float32, device=DEVICE).to(dtype)

        dx = topk_backward(x, y_indx, dy_vals, k, apply_softmax=apply_softmax)
        ref = topk_backward_torch(x, y_indx, dy_vals, k, apply_softmax=apply_softmax)

        torch.testing.assert_close(dx, ref, atol=1e-2, rtol=1e-2)
