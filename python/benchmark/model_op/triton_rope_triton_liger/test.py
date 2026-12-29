# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/triton_rope_triton_liger/test.py。
# 已获公开授权的内部新增测试，适用仓库根 MIT LICENSE（../../../../LICENSE）；
# 被测 kernel 的 BSD-2-Clause 许可和真实 NOTICE 另见 source.py。
# 修改说明：补来源、许可和测试范围，删除历史设备观测；保留测试正文、参数与原容差。
# 保留独立 Torch rotate_half 数学参考；backward 分支对照该参考的 autograd，
# 不是本地 wrapper 的 autograd Function；cos/sin 表生成仍复用本地 helper。
# 固定公开 Liger test/transformers/test_rope.py 使用 Transformers/版本分发、bf16 skip
# 及额外 functional/class 比较；本地不依赖这些路径，不追加 skip 或放宽容差。
# 本地仅覆盖偶数 head_dim，不据公开 functional 测试的奇形状声明本实例支持奇数维。
# 原 benchmark 与测试输入布局不同；本测试的 contiguous 可能分配副本，不证明原存储不变性。
# 未执行测试、编译或 CI 验收；override 比较为数值容差检查，不是 bitwise 保证。
"""Correctness test for _triton_rope against an inlined pure-torch HF-style reference.

This kernel serves both passes through `BACKWARD_PASS: tl.constexpr`:
  BACKWARD_PASS=False → y = x * cos + rotate_half(x) * sin        (rotation R(m))
  BACKWARD_PASS=True  → dx = dy * cos - rotate_half(dy) * sin     (its transpose R(m)^T)
Both are covered here, the gradient path via autograd duality on the reference.

The reference is the HuggingFace Llama rotate_half formulation written from scratch
(x1, x2 = x[..., :d//2], x[..., d//2:] → cat([-x2, x1])), which is an independent math
path from the kernel's two-half load/store scheme.

q may have more heads than k (GQA / MQA); the wrapper reads n_kv_head off the tensor,
so both equal-head and mismatched-head cases are exercised.
"""

import pytest
import torch

from source import build_cos_sin
from source import rope_apply

TARGET_KERNEL = "_triton_rope"
ENTRYPOINT = "rope_apply"
TRIGGER = "BACKWARD_PASS=False → rotation; BACKWARD_PASS=True → its transpose"
LAUNCHED_KERNELS = ["_triton_rope"]

# Tolerances follow upstream Liger test/transformers/test_rope.py.
ATOL = {torch.float32: 1e-5, torch.bfloat16: 1e-1}
RTOL = {torch.float32: 1e-5, torch.bfloat16: 1e-5}


def rotate_half(x):
    """HuggingFace Llama/Mistral rotate_half."""
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def reference_rope(q, k, cos, sin, unsqueeze_dim=1):
    """Inlined pure-torch reference: q * cos + rotate_half(q) * sin."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def _make_inputs(bsz, seq_len, n_q_head, n_kv_head, head_dim, dtype, cos_bsz):
    torch.manual_seed(0)
    q = torch.randn(bsz, n_q_head, seq_len, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(bsz, n_kv_head, seq_len, head_dim, device="cuda", dtype=dtype)
    cos, sin = build_cos_sin(seq_len, head_dim, "cuda", dtype, batch_size=cos_bsz)
    return q, k, cos, sin


@pytest.mark.parametrize(
    "bsz, seq_len, n_q_head, n_kv_head, head_dim",
    [
        (1, 128, 32, 32, 64),
        (2, 128, 32, 32, 64),
        # different q/k heads (GQA)
        (1, 128, 32, 8, 64),
        (2, 128, 32, 8, 64),
        # weird shapes (upstream keeps head_dim even: HF llama/mistral has no odd support)
        (3, 423, 73, 213, 92),
        (3, 423, 73, 155, 92),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cos_bsz_is_one", [True, False])
def test_forward(bsz, seq_len, n_q_head, n_kv_head, head_dim, dtype, cos_bsz_is_one):
    """BACKWARD_PASS=False must match the HF rotation elementwise."""
    cos_bsz = 1 if cos_bsz_is_one else bsz
    q, k, cos, sin = _make_inputs(bsz, seq_len, n_q_head, n_kv_head, head_dim, dtype, cos_bsz)

    cos_ref = cos if cos_bsz == bsz else cos.expand(bsz, -1, -1)
    sin_ref = sin if cos_bsz == bsz else sin.expand(bsz, -1, -1)
    q_ref, k_ref = reference_rope(q, k, cos_ref, sin_ref)

    q_out, k_out, _, _ = rope_apply(q.clone(), k.clone(), cos, sin, backward_pass=False)

    torch.testing.assert_close(q_out, q_ref, atol=ATOL[dtype], rtol=RTOL[dtype])
    torch.testing.assert_close(k_out, k_ref, atol=ATOL[dtype], rtol=RTOL[dtype])


@pytest.mark.parametrize(
    "bsz, seq_len, n_q_head, n_kv_head, head_dim",
    [
        (1, 128, 32, 32, 64),
        (1, 128, 32, 8, 64),
        (2, 128, 32, 8, 64),
        (3, 423, 73, 155, 92),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward_pass_matches_autograd(bsz, seq_len, n_q_head, n_kv_head, head_dim, dtype):
    """BACKWARD_PASS=True must match autograd through the reference rotation."""
    q, k, cos, sin = _make_inputs(bsz, seq_len, n_q_head, n_kv_head, head_dim, dtype, 1)
    dq = torch.randn_like(q)
    dk = torch.randn_like(k)

    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    q_ref, k_ref = reference_rope(qr, kr, cos.expand(bsz, -1, -1), sin.expand(bsz, -1, -1))
    torch.autograd.backward((q_ref, k_ref), (dq.clone(), dk.clone()))

    dq_out, dk_out, _, _ = rope_apply(dq.clone(), dk.clone(), cos, sin, backward_pass=True)

    torch.testing.assert_close(dq_out, qr.grad, atol=ATOL[dtype], rtol=RTOL[dtype])
    torch.testing.assert_close(dk_out, kr.grad, atol=ATOL[dtype], rtol=RTOL[dtype])


def test_forward_then_backward_is_identity():
    """R(m)^T R(m) = I: applying both passes must return the original tensors."""
    q, k, cos, sin = _make_inputs(2, 256, 16, 4, 64, torch.float32, 1)
    q_rot, k_rot, _, _ = rope_apply(q.clone(), k.clone(), cos, sin, backward_pass=False)
    q_back, k_back, _, _ = rope_apply(q_rot, k_rot, cos, sin, backward_pass=True)
    torch.testing.assert_close(q_back, q, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_back, k, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_warps", [1, 2, 8])
def test_num_warps_override_matches_default(num_warps):
    """按原容差比较调度覆盖，不声明 bitwise 一致或已观察到设备误差。"""
    q, k, cos, sin = _make_inputs(2, 512, 32, 8, 128, torch.float32, 1)
    q_default, k_default, _, _ = rope_apply(q.clone(), k.clone(), cos, sin)
    q_over, k_over, _, _ = rope_apply(q.clone(), k.clone(), cos, sin, num_warps=num_warps)
    torch.testing.assert_close(q_default, q_over, atol=ATOL[torch.float32], rtol=RTOL[torch.float32])
    torch.testing.assert_close(k_default, k_over, atol=ATOL[torch.float32], rtol=RTOL[torch.float32])


def test_mqa_single_kv_head():
    """MQA: a single kv head against many q heads still masks correctly."""
    q, k, cos, sin = _make_inputs(1, 64, 16, 1, 64, torch.float32, 1)
    q_ref, k_ref = reference_rope(q, k, cos, sin)
    q_out, k_out, _, _ = rope_apply(q.clone(), k.clone(), cos, sin)
    torch.testing.assert_close(q_out, q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_out, k_ref, atol=1e-5, rtol=1e-5)
