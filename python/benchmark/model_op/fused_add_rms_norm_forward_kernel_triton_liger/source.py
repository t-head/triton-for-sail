# SPDX-License-Identifier: BSD-2-Clause
# Liger fused residual-add + RMSNorm forward — S = X + R; Y = (S / RMS(S)) * (offset + W)
# Extracted from Liger-Kernel (src/liger_kernel/ops/fused_add_rms_norm.py)
# Repo: https://github.com/linkedin/Liger-Kernel
# Branch: main
# Commit: e44a5fe
# Extracted at: 2026-07-30
#
# Instance: fused_add_rms_norm_forward_kernel_triton_liger
# Kernel: _fused_add_rms_norm_forward_kernel
# DSL: Triton (triton.language)
# Algorithm: Fused Add RMS Normalization
# Entry point: fused_add_rms_norm_forward
# Trigger: default — this wrapper has a single launch path and always launches
#   _fused_add_rms_norm_forward_kernel. Upstream has no dispatch alternative yet
#   (its source carries a "TODO: add _block_fused_add_rms_norm_forward_kernel").
# Launched kernels: _fused_add_rms_norm_forward_kernel
# Devices: PPU-ZW810E
# Test: test.py
# Bench: bench.py
#
# Upstream is derived from Liger's rms_norm kernel, which incorporates code from
# Unsloth (Apache-2.0):
# https://github.com/unslothai/unsloth/blob/main/unsloth/kernels/rms_layernorm.py
#
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/fused_add_rms_norm_forward_kernel_triton_liger/source.py。
# 固定公开对照：linkedin/Liger-Kernel @ e44a5fe86d3ee00def43913329e4c4ff70c3b416，
# src/liger_kernel/ops/fused_add_rms_norm.py、rms_norm.py、utils.py。
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# BSD-2-Clause 全文：../licenses/Liger-Kernel-BSD-2-Clause.txt；
# 真实上游 NOTICE：../licenses/Liger-Kernel-NOTICE.txt。
# 保留原 BSD SPDX；以下 Apache 与 MIT 适配条款同时适用于对应代码，不将其改标 BSD。
#
# RMSNorm 和 calculate_settings 的固定适配来源：unslothai/unsloth @
# fd753fed99ed5f10ef8a9b7139588d9de9ddecfb，unsloth/kernels/rms_layernorm.py、utils.py。
# This file incorporates code from Unsloth licensed under the Apache License, Version 2.0.
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Modifications made by Yanning Chen, 2024.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Apache-2.0 全文及原附录：../licenses/Unsloth-Apache-2.0.txt。
#
# Liger NOTICE 与 RMSNorm 引用了 Triton layer-norm tutorial；固定公开许可对照：
# triton-lang/triton @ da40a1e984bf57c4708daf603eb427442025f99b，
# python/tutorials/05-layer-norm.py、LICENSE。此对照不冒称历史适配 SHA。
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# Copyright (c) 2023 OpenAI（保留 Liger NOTICE 的原归属）。
# MIT 全文：../licenses/Triton-Tutorial-MIT.txt；不收录 tutorial 的 Apex、backward 或基准代码。
#
# 修改说明：保留固定 MR 的 forward 计算正文、常量、内联设置与 wrapper；
# MR 改为三级 rsqrt 导入回退、内联 HIP 检查、移动 MAX_FUSED_SIZE、改写错误文本，
# wrapper 增加默认值、contiguous、shape 检查和 warps/stages override。
# 不收录上游 backward、autograd Function、XPU/NPU 或多块路径；原文 backward 说明仅指上游。
# 上述 Devices 元数据来自固定 MR，不表示已完成该设备或 CI 验收；不声称上游整文件字节一致。

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.libdevice import rsqrt
except ImportError:
    try:
        from triton.language.extra.cuda.libdevice import rsqrt
    except ImportError:
        from triton.language.math import rsqrt


# --- inlined utils (upstream liger_kernel/ops/utils.py) ---

_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)

_str_to_casting_mode = {
    "llama": _CASTING_MODE_LLAMA.value,
    "gemma": _CASTING_MODE_GEMMA.value,
    "none": _CASTING_MODE_NONE.value,
}

MAX_FUSED_SIZE = 65536

# Upstream hardcodes num_stages=2 for this kernel (unlike plain rms_norm, which leaves it
# at the Triton default). The wrapper keeps 2 as the default and allows an override.
DEFAULT_NUM_STAGES = 2


def calculate_settings(n):
    """Upstream heuristic: BLOCK_SIZE must cover a whole row; num_warps grows with it.

    The returned num_warps is only a default — the wrapper accepts an override so a bench
    can sweep it (the upstream values were tuned on NVIDIA hardware).
    """
    BLOCK_SIZE = triton.next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(f"Cannot launch Triton kernel since n = {n} exceeds {MAX_FUSED_SIZE}.")
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 16 if torch.version.hip is not None else 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


@triton.jit
def _fused_add_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,  # output residual
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,  # input residual
    R_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,  # constexpr so the `if` blocks can be optimized out
    BLOCK_SIZE: tl.constexpr,
):
    """
    This kernel computes the following:
    1. hidden_states = residual + hidden_states
    2. residual = hidden_states
    3. hidden_states = rmsnorm(hidden_states)

    This is a commonly used pattern in the decoder layers of LLMs.
    Some examples:
    1. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/qwen3/modeling_qwen3.py#L271
    2. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/llama4/modeling_llama4.py#L393

    This kernel is inspired by the rms_norm forward kernel, and is adapted to support the residual addition in the forward pass.
    The backward pass is also adapted to support the residual addition in the backward pass.
    """

    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    Y_ptr += row_idx * Y_row_stride
    S_ptr += row_idx * S_row_stride
    X_ptr += row_idx * X_row_stride
    R_ptr += row_idx * R_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0)
    R_row = tl.load(R_ptr + col_offsets, mask=mask, other=0)
    S_row = X_row + R_row
    tl.store(S_ptr + col_offsets, S_row, mask=mask)
    S_row_dtype = S_row.dtype
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0)

    # On Llama, only rstd is computed on fp32
    if casting_mode == _CASTING_MODE_LLAMA:
        S_row = S_row.to(tl.float32)

    # Gemma computes everything on fp32, and then casts back the output to the original dtype
    if casting_mode == _CASTING_MODE_GEMMA:
        W_row = W_row.to(tl.float32)
        S_row = S_row.to(tl.float32)

    if casting_mode == _CASTING_MODE_NONE:
        eps = eps.to(S_row_dtype)
        offset = offset.to(S_row_dtype)

    mean_square = tl.sum(S_row * S_row, axis=0) / n_cols
    rstd = rsqrt(mean_square + eps)

    # We can save time by caching rms with minimal memory overhead
    # because rms is much smaller compared to X_row, as rms is for each row.
    # However, on the computation side, it can save 4 operations (*, sum, /, sqrt).
    tl.store(RSTD_ptr, rstd)

    S_row = S_row * rstd

    # On Llama, the multiplication with the weight is done on the original dtype
    if casting_mode == _CASTING_MODE_LLAMA:
        S_row = S_row.to(S_row_dtype)

    Y_row = S_row * (offset + W_row)

    if casting_mode == _CASTING_MODE_GEMMA:
        Y_row = Y_row.to(S_row_dtype)

    tl.store(Y_ptr + col_offsets, Y_row, mask=mask)


def fused_add_rms_norm_forward(
    X, R, W, eps=1e-6, offset=0.0, casting_mode="llama", num_warps=None, num_stages=None
):
    """Launch _fused_add_rms_norm_forward_kernel.

    Returns (Y, S, RSTD, BLOCK_SIZE, num_warps, num_stages, casting_mode); Y is the
    normalized output and S = X + R is the updated residual. The trailing values are the
    state the backward instance consumes.
    """
    if not isinstance(casting_mode, int):
        assert casting_mode in _str_to_casting_mode, f"Invalid casting mode: {casting_mode}"
        casting_mode = _str_to_casting_mode[casting_mode]
    else:
        assert casting_mode in _str_to_casting_mode.values(), f"Invalid casting mode: {casting_mode}"

    shape = X.shape
    dim = shape[-1]
    X = X.contiguous().view(-1, dim)
    R = R.contiguous().view(-1, dim)
    W = W.contiguous()
    n_rows, n_cols = X.shape
    BLOCK_SIZE, default_warps = calculate_settings(n_cols)
    if num_warps is None:
        num_warps = default_warps
    if num_stages is None:
        num_stages = DEFAULT_NUM_STAGES

    Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    S = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    # RSTD is to cache rstd for each row
    # RSTD is always computed/stored in fp32 if we are using Llama or Gemma casting mode
    rstd_dtype = torch.float32 if casting_mode in (_CASTING_MODE_LLAMA.value, _CASTING_MODE_GEMMA.value) else X.dtype
    RSTD = torch.empty(n_rows, dtype=rstd_dtype, device=X.device)

    # Check constraints.
    assert X.shape == R.shape, "hidden_states and residual must have the same shape"
    assert X.shape[1] == W.shape[0], "hidden size mismatch between X and W"

    _fused_add_rms_norm_forward_kernel[(n_rows,)](
        Y,
        Y.stride(0),
        S,
        S.stride(0),
        X,
        X.stride(0),
        R,
        R.stride(0),
        W,
        W.stride(0),
        RSTD,
        RSTD.stride(0),
        n_cols,
        eps,
        offset,
        casting_mode=casting_mode,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return Y.view(*shape), S.view(*shape), RSTD, BLOCK_SIZE, num_warps, num_stages, casting_mode
