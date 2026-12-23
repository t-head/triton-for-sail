# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/fused_add_rms_norm_forward_kernel_triton_liger/test.py。
# 已获公开授权的内部新增测试，适用仓库根 MIT LICENSE（../../../../LICENSE）。
# 被测 source 的 BSD/Apache/MIT 适配条款及真实 NOTICE 另见 source.py。
# 修改说明：仅补来源、许可和测试范围说明，保留固定 MR 测试正文、参数与原容差。
# 保留独立 Torch 数学参考、Y/S/RSTD 检查及 fp32 路径的 F.rms_norm 交叉检查；
# 本地测试没有上游 autograd/backward、flaky rerun、bf16 skip 或 known-edge xfail 标记。
# 固定公开 Liger test/transformers/test_fused_add_rms_norm.py 的 bf16 none/奇形状存在 xfail；
# 不将其追加到本地测试，不放宽原容差，不声称测试已执行或 CI 验收。
# benchmark 中 W 使用默认 dtype；专门的 dtype-mix 测试则显式 fp32，不混为同一保证。
"""Correctness test for _fused_add_rms_norm_forward_kernel against an inlined torch reference.

Forward-only instance: no autograd here (the gradient path is a separate instance).
The reference is a pure-torch S = X + R followed by RMSNorm, written from the kernel's math
so each casting mode's rounding placement is mirrored. Both outputs are asserted: the
normalized Y and the updated residual S.
"""

import pytest
import torch
import torch.nn.functional as F

from source import calculate_settings
from source import fused_add_rms_norm_forward

TARGET_KERNEL = "_fused_add_rms_norm_forward_kernel"
ENTRYPOINT = "fused_add_rms_norm_forward"
TRIGGER = "default — single launch path, always launches _fused_add_rms_norm_forward_kernel"
LAUNCHED_KERNELS = ["_fused_add_rms_norm_forward_kernel"]

# Tolerances follow upstream Liger test/transformers/test_fused_add_rms_norm.py.
ATOL = {torch.float32: 1e-4, torch.bfloat16: 2e-1}
RTOL = {torch.float32: 1e-6, torch.bfloat16: 2e-2}


def reference_fused_add_rms_norm(X, R, W, eps, offset, casting_mode):
    """Inlined pure-torch reference: S = X + R, then RMSNorm with the mode's cast placement."""
    S = X + R
    orig_dtype = S.dtype
    if casting_mode == "llama":
        rstd = torch.rsqrt(S.float().pow(2).mean(-1, keepdim=True) + eps)
        Y = (S.float() * rstd).to(orig_dtype) * (offset + W)
    elif casting_mode == "gemma":
        rstd = torch.rsqrt(S.float().pow(2).mean(-1, keepdim=True) + eps)
        Y = ((S.float() * rstd) * (offset + W.float())).to(orig_dtype)
    else:
        rstd = torch.rsqrt(S.pow(2).mean(-1, keepdim=True) + eps)
        Y = S * rstd * (offset + W)
    return Y, S, rstd.squeeze(-1)


# Assertion-bearing upstream matrix: test/transformers/test_fused_add_rms_norm.py:90-180.
@pytest.mark.parametrize("shape", [(2, 128, 512), (5, 123, 123)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "casting_mode,offset", [("llama", 0.0), ("gemma", 1.0), ("none", 0.0)]
)
def test_forward(shape, dtype, casting_mode, offset):
    torch.manual_seed(0)
    H = shape[-1]
    X = torch.randn(*shape, device="cuda", dtype=dtype)
    R = torch.randn(*shape, device="cuda", dtype=dtype)
    W = torch.ones(H, device="cuda", dtype=dtype)

    Y, S, RSTD, _, _, _, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, offset, casting_mode)
    Y_ref, S_ref, RSTD_ref = reference_fused_add_rms_norm(X, R, W, 1e-6, offset, casting_mode)

    atol, rtol = ATOL[dtype], RTOL[dtype]
    torch.testing.assert_close(Y, Y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(S, S_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        RSTD.view(*shape[:-1]).float(), RSTD_ref.float(), atol=atol, rtol=rtol
    )


def test_benchmark_specialization_bf16_inputs_fp32_ones_weight():
    """Cover the exact upstream benchmark dtype mix, shape, and execution defaults."""
    torch.manual_seed(0)
    X = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
    R = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
    W = torch.ones(4096, device="cuda", dtype=torch.float32)

    Y, S, RSTD, _, used_warps, used_stages, _ = fused_add_rms_norm_forward(
        X, R, W, 1e-6, 0.0, "llama", num_warps=8, num_stages=2
    )
    Y_ref, S_ref, RSTD_ref = reference_fused_add_rms_norm(
        X, R, W, 1e-6, 0.0, "llama"
    )

    assert X.dtype == R.dtype == torch.bfloat16
    assert W.dtype == torch.float32
    assert used_warps == 8
    assert used_stages == 2
    torch.testing.assert_close(
        Y, Y_ref.to(Y.dtype), atol=ATOL[torch.bfloat16], rtol=RTOL[torch.bfloat16]
    )
    torch.testing.assert_close(S, S_ref, atol=0, rtol=0)
    torch.testing.assert_close(
        RSTD.float(), RSTD_ref.float(), atol=ATOL[torch.bfloat16], rtol=RTOL[torch.bfloat16]
    )


def test_residual_output_is_exact_sum():
    """S is stored before any cast, so it must be the bit-exact X + R in the input dtype."""
    torch.manual_seed(0)
    X = torch.randn(128, 2048, device="cuda", dtype=torch.bfloat16)
    R = torch.randn(128, 2048, device="cuda", dtype=torch.bfloat16)
    W = torch.ones(2048, device="cuda", dtype=torch.bfloat16)

    _, S, _, _, _, _, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, 0.0, "llama")
    torch.testing.assert_close(S, X + R, atol=0, rtol=0)
    assert S.dtype == torch.bfloat16


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_gemma_offset(offset):
    """Gemma shifts the weight by a constant: Y = (S / RMS(S)) * (W + 1.0)."""
    torch.manual_seed(0)
    X = torch.randn(256, 2048, device="cuda", dtype=torch.float32)
    R = torch.randn(256, 2048, device="cuda", dtype=torch.float32)
    W = torch.ones(2048, device="cuda", dtype=torch.float32)

    Y, _, _, _, _, _, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, offset, "gemma")
    Y_ref, _, _ = reference_fused_add_rms_norm(X, R, W, 1e-6, offset, "gemma")
    torch.testing.assert_close(Y, Y_ref, atol=1e-4, rtol=1e-6)


def test_matches_torch_functional_rms_norm():
    """Independent cross-check against F.rms_norm on the fp32 / offset=0 path."""
    torch.manual_seed(0)
    X = torch.randn(64, 1024, device="cuda", dtype=torch.float32)
    R = torch.randn(64, 1024, device="cuda", dtype=torch.float32)
    W = torch.ones(1024, device="cuda", dtype=torch.float32)

    Y, S, _, _, _, _, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, 0.0, "llama")
    Y_ref = F.rms_norm(S, (1024,), W, 1e-6)
    torch.testing.assert_close(Y, Y_ref, atol=1e-4, rtol=1e-6)


def test_3d_input_keeps_shape():
    """(B, T, H) input is flattened internally and both outputs keep the original shape."""
    torch.manual_seed(0)
    X = torch.randn(4, 64, 512, device="cuda", dtype=torch.float32)
    R = torch.randn(4, 64, 512, device="cuda", dtype=torch.float32)
    W = torch.ones(512, device="cuda", dtype=torch.float32)

    Y, S, RSTD, _, _, _, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, 0.0, "llama")
    assert Y.shape == X.shape
    assert S.shape == X.shape
    assert RSTD.shape == (4 * 64,)

    Y_ref, S_ref, _ = reference_fused_add_rms_norm(X, R, W, 1e-6, 0.0, "llama")
    torch.testing.assert_close(Y, Y_ref, atol=1e-4, rtol=1e-6)
    torch.testing.assert_close(S, S_ref, atol=0, rtol=0)


@pytest.mark.parametrize("num_warps", [4, 8, 16, 32])
def test_num_warps_override_matches_default(num_warps):
    """The num_warps override must not change results, only scheduling."""
    torch.manual_seed(0)
    X = torch.randn(512, 4096, device="cuda", dtype=torch.float32)
    R = torch.randn(512, 4096, device="cuda", dtype=torch.float32)
    W = torch.ones(4096, device="cuda", dtype=torch.float32)
    _, default_warps = calculate_settings(4096)

    Y_default, S_default, _, _, used, used_stages, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, 0.0, "llama")
    assert used == default_warps
    assert used_stages == 2  # upstream hardcodes num_stages=2 for this kernel
    Y_over, S_over, _, _, _, _, _ = fused_add_rms_norm_forward(
        X, R, W, 1e-6, 0.0, "llama", num_warps=num_warps
    )
    torch.testing.assert_close(Y_default, Y_over, atol=1e-4, rtol=1e-6)
    torch.testing.assert_close(S_default, S_over, atol=0, rtol=0)


@pytest.mark.parametrize("num_stages", [2, 3, 4])
def test_num_stages_override_matches_default(num_stages):
    """The num_stages override must not change results, only scheduling."""
    torch.manual_seed(0)
    X = torch.randn(256, 2048, device="cuda", dtype=torch.float32)
    R = torch.randn(256, 2048, device="cuda", dtype=torch.float32)
    W = torch.ones(2048, device="cuda", dtype=torch.float32)

    Y_default, _, _, _, _, _, _ = fused_add_rms_norm_forward(X, R, W, 1e-6, 0.0, "llama")
    Y_over, _, _, _, _, _, _ = fused_add_rms_norm_forward(
        X, R, W, 1e-6, 0.0, "llama", num_stages=num_stages
    )
    torch.testing.assert_close(Y_default, Y_over, atol=1e-4, rtol=1e-6)
