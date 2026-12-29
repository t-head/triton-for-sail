# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/layer_norm_backward_kernel_triton_liger/test.py。
# 已获公开授权的内部新增测试，适用仓库根 MIT LICENSE（../../../../LICENSE）；
# 被测内核和设置 helper 的 BSD/Apache 归属及真实 NOTICE 另见 source.py。
# 修改说明：补来源、许可和测试范围，修正统计同值、调度和 guard 注释；保留执行正文、原容差。
# 独立可微 Torch forward/autograd 提供 DX 参考，DW/DB 对照 fp64 pass；
# DW/DB 的 atol 原本就是 RTOL[dtype] * ref.abs().max()，不是逐元素上游固定 atol，不另放宽。
# 被测统计由本地 helper 提供，与公开 forward 同存储 dtype 策略，不保证逐位相同；
# supplied/recomputed 检查比较两次相同 Torch helper 路径，不是与公开 forward 比较。
# 保留六组2D shape、两 dtype、3D shape、warps/stages override 和超宽拒绝；3D 仅比较 DX 数值，
# DW/DB 在该项仅检查 shape；其数值比较由2D测试覆盖，不追加 pytest.main/skip/xfail/rerun。
# 公开 functional/class 与本地直接 wrapper 覆盖不同，未执行测试、编译或设备/CI 验收。
"""Correctness test for _layer_norm_backward_kernel via autograd duality.

An inlined differentiable pure-torch LayerNorm forward provides the reference gradients;
the kernel uses locally computed (Mean, RSTD) with the forward's storage dtype policy
(computed in fp32, stored in the input dtype — see source.compute_mean_rstd).

DW and DB sum over all rows, so individual entries can land near zero through
cancellation while the summed terms are O(1). They are therefore compared against an
fp64 pass with a tolerance scaled by the reference tensor's own magnitude rather than
per element; DX is compared with the plain upstream tolerances.
"""

import pytest
import torch

from source import compute_mean_rstd
from source import layer_norm_backward

TARGET_KERNEL = "_layer_norm_backward_kernel"
ENTRYPOINT = "layer_norm_backward"
TRIGGER = "default — single launch path, always launches _layer_norm_backward_kernel"
LAUNCHED_KERNELS = ["_layer_norm_backward_kernel"]

# Tolerances follow upstream Liger test/transformers/test_layer_norm.py
# (fp32: 1e-5/1e-5, bf16: 2e-2/2e-2 "relaxed for bfloat16 due to lower precision").
ATOL = {torch.float32: 1e-5, torch.bfloat16: 2e-2}
RTOL = {torch.float32: 1e-5, torch.bfloat16: 2e-2}


def reference_forward(X, W, B, eps):
    """Differentiable pure-torch LayerNorm; statistics in fp32 (fp64 when fed fp64)."""
    acc = torch.float64 if X.dtype == torch.float64 else torch.float32
    Xa = X.to(acc)
    mean = Xa.mean(-1, keepdim=True)
    X_centered = Xa - mean
    var = (X_centered * X_centered).mean(-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    return (X_centered * rstd * W.to(acc) + B.to(acc)).to(X.dtype)


def assert_summed(got, ref, dtype):
    """Row-summed gradients: tolerance scales with the reference tensor's magnitude."""
    tol = RTOL[dtype] * ref.abs().max().item()
    torch.testing.assert_close(got, ref, atol=tol, rtol=RTOL[dtype])


def _run(shape, dtype, eps=1e-6):
    torch.manual_seed(0)
    n_rows, H = shape
    X = torch.randn(n_rows, H, device="cuda", dtype=dtype)
    W = torch.randn(H, device="cuda", dtype=dtype)
    B = torch.randn(H, device="cuda", dtype=dtype)
    dY = torch.randn(n_rows, H, device="cuda", dtype=dtype)

    xr = X.detach().clone().requires_grad_(True)
    wr = W.detach().clone().requires_grad_(True)
    br = B.detach().clone().requires_grad_(True)
    reference_forward(xr, wr, br, eps).backward(dY.clone())

    Mean, RSTD = compute_mean_rstd(X, eps)
    DX, DW, DB = layer_norm_backward(dY.clone(), X, W, B, Mean, RSTD, eps)

    xd = X.detach().double().requires_grad_(True)
    wd = W.detach().double().requires_grad_(True)
    bd = B.detach().double().requires_grad_(True)
    reference_forward(xd, wd, bd, eps).backward(dY.double())

    return (DX, xr.grad), (DW.double(), wd.grad), (DB.double(), bd.grad)


@pytest.mark.parametrize(
    "shape",
    [
        (16, 64),
        (64, 128),
        (1, 1023),  # near power-of-2 hidden: exercises the BLOCK_SIZE mask
        (21, 256),
        (1, 1500),
        (1024, 4096),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward(shape, dtype):
    (DX, DX_ref), (DW, DW_ref), (DB, DB_ref) = _run(shape, dtype)
    torch.testing.assert_close(DX, DX_ref, atol=ATOL[dtype], rtol=RTOL[dtype])
    assert_summed(DW, DW_ref, dtype)
    assert_summed(DB, DB_ref, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_3d_input_keeps_shape(dtype):
    """(B, T, H) input is flattened to rows internally and DX is reshaped back."""
    torch.manual_seed(0)
    X = torch.randn(4, 64, 512, device="cuda", dtype=dtype)
    W = torch.randn(512, device="cuda", dtype=dtype)
    B = torch.randn(512, device="cuda", dtype=dtype)
    dY = torch.randn(4, 64, 512, device="cuda", dtype=dtype)

    xr = X.detach().clone().requires_grad_(True)
    wr = W.detach().clone().requires_grad_(True)
    br = B.detach().clone().requires_grad_(True)
    reference_forward(xr, wr, br, 1e-6).backward(dY.clone())

    DX, DW, DB = layer_norm_backward(dY.clone(), X, W, B)
    assert DX.shape == X.shape
    assert DW.shape == W.shape and DB.shape == B.shape
    torch.testing.assert_close(DX, xr.grad, atol=ATOL[dtype], rtol=RTOL[dtype])


def test_recomputed_stats_match_supplied():
    """Omitting Mean/RSTD recomputes them with torch and must give identical results."""
    torch.manual_seed(0)
    X = torch.randn(128, 1024, device="cuda", dtype=torch.float32)
    W = torch.randn(1024, device="cuda", dtype=torch.float32)
    B = torch.randn(1024, device="cuda", dtype=torch.float32)
    dY = torch.randn(128, 1024, device="cuda", dtype=torch.float32)

    Mean, RSTD = compute_mean_rstd(X, 1e-6)
    a = layer_norm_backward(dY.clone(), X, W, B, Mean, RSTD, 1e-6)
    b = layer_norm_backward(dY.clone(), X, W, B, None, None, 1e-6)
    for got, ref in zip(a, b):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("num_warps, num_stages", [(4, None), (16, 2), (8, 4)])
def test_exec_param_overrides_match_default(num_warps, num_stages):
    """按原 atol/rtol 检查调度覆盖，不声明 bitwise 一致或设备观测。"""
    torch.manual_seed(0)
    X = torch.randn(512, 4096, device="cuda", dtype=torch.float32)
    W = torch.randn(4096, device="cuda", dtype=torch.float32)
    B = torch.randn(4096, device="cuda", dtype=torch.float32)
    dY = torch.randn(512, 4096, device="cuda", dtype=torch.float32)

    base = layer_norm_backward(dY.clone(), X, W, B, None, None, 1e-6)
    tuned = layer_norm_backward(
        dY.clone(), X, W, B, None, None, 1e-6, num_warps=num_warps, num_stages=num_stages
    )
    for got, ref in zip(tuned, base):
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_feature_dim_too_large_raises():
    """保留 MAX_FUSED_SIZE=65536 的拒绝语义；MR 改写错误文本，不声称逐字相同。"""
    X = torch.randn(2, 65537, device="cuda", dtype=torch.float32)
    W = torch.randn(65537, device="cuda", dtype=torch.float32)
    B = torch.randn(65537, device="cuda", dtype=torch.float32)
    dY = torch.randn(2, 65537, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError):
        layer_norm_backward(dY, X, W, B)
