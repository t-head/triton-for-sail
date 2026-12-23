# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/softmax_single_block_forward_kernel_triton_liger/test.py。
# 修改说明：仅增加固定来源、公开授权与许可路径；保留测试正文、参数和容差，未执行测试。
# 本测试为已获公开授权的内部新增代码，适用仓库根 MIT LICENSE。
# 被测 Liger 内核的 BSD-2-Clause 及真实 NOTICE 见 ../licenses/Liger-Kernel-BSD-2-Clause.txt、../licenses/Liger-Kernel-NOTICE.txt。
# 被调用的内联 Unsloth helper 另适用 Apache-2.0，见 ../licenses/Unsloth-Apache-2.0.txt。
"""Correctness test for _softmax_single_block_forward_kernel against an inlined
PyTorch reference.

Forward-only instance: no autograd here (the gradient path is a separate instance).
The reference is a plain F.softmax(x, dim=-1) — an independent math path from the
kernel's load/max/exp/sum/divide sequence.

Tolerances follow upstream Liger test/transformers/test_softmax.py
(fp32: atol=rtol=1e-5, bf16: atol=rtol=5e-2).
"""

import pytest
import torch
import torch.nn.functional as F

from source import calculate_settings
from source import softmax_single_block_forward

TARGET_KERNEL = "_softmax_single_block_forward_kernel"
ENTRYPOINT = "softmax_single_block_forward"
TRIGGER = "n_cols <= BLOCK_SIZE = next_power_of_2(n_cols) — upstream's default softmax path"
LAUNCHED_KERNELS = ["_softmax_single_block_forward_kernel"]

# Tolerances follow upstream Liger test/transformers/test_softmax.py.
ATOL = {torch.float32: 1e-5, torch.bfloat16: 5e-2}
RTOL = {torch.float32: 1e-5, torch.bfloat16: 5e-2}


def reference_softmax(x):
    """Inlined pure-torch reference: row-wise softmax over the last dim."""
    return F.softmax(x, dim=-1)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 8),
        (4, 16),
        (1, 1023),  # large single row, not a power of two -> exercises the column mask
        (3, 7, 256),  # 3D input
        (128, 4096),
        (1, 2, 4095),  # 3D input with a masked tail
        (64, 8192),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forward(shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(*shape, device="cuda", dtype=dtype)

    y, block_size, _ = softmax_single_block_forward(x)
    y_ref = reference_softmax(x)

    assert y.shape == x.shape
    assert block_size >= shape[-1]
    torch.testing.assert_close(y.float(), y_ref.float(), atol=ATOL[dtype], rtol=RTOL[dtype])


def test_rows_sum_to_one():
    """Softmax rows must normalize; masked lanes must not leak into the denominator."""
    torch.manual_seed(0)
    x = torch.randn(97, 1023, device="cuda", dtype=torch.float32)
    y, _, _ = softmax_single_block_forward(x)
    ones = torch.ones(97, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(y.sum(dim=-1), ones, atol=1e-5, rtol=1e-5)


def test_large_magnitude_is_stable():
    """The row max subtraction keeps exp() finite for large inputs."""
    torch.manual_seed(0)
    x = torch.randn(16, 2048, device="cuda", dtype=torch.float32) * 200.0
    y, _, _ = softmax_single_block_forward(x)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, reference_softmax(x), atol=1e-5, rtol=1e-5)


def test_num_warps_override_matches_default():
    """The num_warps override is a scheduling axis: same result up to reduction order.

    It is not bit-exact — the warp count changes the shape of the intra-tile reduction
    tree for the row max and the row sum — so this asserts a tight fp tolerance.
    """
    torch.manual_seed(0)
    x = torch.randn(512, 4096, device="cuda", dtype=torch.float32)
    _, default_warps = calculate_settings(4096)
    assert default_warps == 8

    y_default, _, used = softmax_single_block_forward(x)
    assert used == default_warps
    y_override, _, _ = softmax_single_block_forward(x, num_warps=16)
    torch.testing.assert_close(y_default, y_override, atol=1e-6, rtol=1e-5)


def test_row_width_over_max_fused_size_is_rejected():
    """calculate_settings caps the single-block regime at 64K columns."""
    with pytest.raises(RuntimeError):
        calculate_settings(65537)
