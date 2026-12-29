# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 修改说明：增加固定公开对照提交与许可路径，清理未验证的调度保证说明；保留 MR 执行正文。
# 公开对照：vllm-project/vllm@51a99565c398c8320de8131e07731c75c52eb87c
# 许可全文：../licenses/Apache-2.0.txt
# Batch-invariant RMS Normalization
# Extracted from vLLM (vllm/model_executor/layers/batch_invariant.py)
# Repo: https://github.com/vllm-project/vllm
# Branch: main
# Commit: 51a99565c3
#
# Instance: rms_norm_kernel_triton_vllm
# Kernel: _rms_norm_kernel
# DSL: Triton (triton.language)
# Algorithm: RMS Normalization
# Devices: 来源 MR 标注的 NVIDIA Blackwell 数据中心卡
# Entry point: rms_norm
# Trigger: bench calls rms_norm(x, weight) with fixed (batch_size, hidden_size) and dtype; wrapper launches _rms_norm_kernel with BLOCK_SIZE=1024
# Launched kernels: _rms_norm_kernel

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton JIT kernel
# ---------------------------------------------------------------------------

@triton.jit
def _rms_norm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute RMS normalization along the last dimension of a 2D tensor.
    RMS Norm: y = x / sqrt(mean(x^2) + eps) * weight
    Each block handles one row of the input tensor.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Compute sum of squares in float32 to avoid overflow
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        vals_f32 = vals.to(tl.float32)
        sq_vals = vals_f32 * vals_f32
        sum_sq += tl.sum(tl.where(mask, sq_vals, 0.0))

    # Step 2: Compute RMS (root mean square) in float32
    mean_sq = sum_sq / n_cols
    rms = tl.sqrt(mean_sq + eps)
    inv_rms = 1.0 / rms

    # Step 3: Normalize and apply weight
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
        vals_f32 = vals.to(tl.float32)
        weight_f32 = weight.to(tl.float32)
        output_f32 = vals_f32 * inv_rms * weight_f32
        output = output_f32.to(vals.dtype)
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)


# ---------------------------------------------------------------------------
# Python launcher wrapper
# ---------------------------------------------------------------------------

def rms_norm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    num_warps: int = 4,
    block_size: int | None = None,
) -> torch.Tensor:
    """RMS normalization along the last dimension.

    Args:
        input: (..., hidden_size) input tensor.
        weight: (hidden_size,) learnable scale.
        eps: numerical stability constant.

    Returns:
        Normalized tensor of the same shape and dtype as input.
    """
    assert weight.dim() == 1, "Weight must be 1-dimensional"
    assert input.shape[-1] == weight.shape[0], (
        f"Input last dim ({input.shape[-1]}) must match weight dim ({weight.shape[0]})"
    )

    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1]).contiguous()
    weight = weight.contiguous()

    n_rows, n_cols = input_2d.shape

    output = torch.empty_like(input_2d)
    # 固定公开 wrapper 默认使用1024，本地保留 block_size override。
    # 内核分块循环并使用尾部 mask；不据此保证任意2的幂调度在目标设备上合法或正确。
    # 独立 CI 仅启用清单中的 BLOCK_SIZE=1024，不表示其他 override 已验收。
    BLOCK_SIZE = 1024 if block_size is None else block_size
    grid = (n_rows,)
    _rms_norm_kernel[grid](
        input_2d,
        weight,
        output,
        input_2d.stride(0),
        output.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return output.reshape(original_shape)
