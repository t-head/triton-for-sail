# SPDX-License-Identifier: BSD-2-Clause
# Liger LayerNorm backward — dx / dw / db for y = (x - mean) * rstd * w + b
# Extracted from Liger-Kernel (src/liger_kernel/ops/layer_norm.py)
# Repo: https://github.com/linkedin/Liger-Kernel
# Branch: main
# Commit: e44a5fe
# Extracted at: 2026-07-30
#
# Instance: layer_norm_backward_kernel_triton_liger
# Kernel: _layer_norm_backward_kernel
# DSL: Triton (triton.language)
# Algorithm: Layer Normalization
# Entry point: layer_norm_backward
# Trigger: default — this wrapper has a single launch path and always launches
#   _layer_norm_backward_kernel. Upstream layer_norm_backward() has no dispatch
#   alternative: every LayerNorm backward goes through this kernel.
# Launched kernels: _layer_norm_backward_kernel
# Devices: PPU-ZW810E
# Test: test.py
# Bench: bench.py
#
# References (from the upstream kernel docstring):
# https://arxiv.org/abs/1607.06450
# https://github.com/karpathy/llm.c/blob/master/doc/layernorm/layernorm.md
#
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/layer_norm_backward_kernel_triton_liger/source.py。
# 固定公开对照：linkedin/Liger-Kernel @ e44a5fe86d3ee00def43913329e4c4ff70c3b416，
# src/liger_kernel/ops/layer_norm.py、utils.py。
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# BSD-2-Clause 全文及真实 NOTICE：../licenses/Liger-Kernel-BSD-2-Clause.txt、
# ../licenses/Liger-Kernel-NOTICE.txt。
# calculate_settings 适配自 unslothai/unsloth @ fd753fed99ed5f10ef8a9b7139588d9de9ddecfb，
# unsloth/kernels/utils.py；Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Modifications made by Yanning Chen, 2024.
# helper 的 Apache-2.0 全文及原附录见 ../licenses/Unsloth-Apache-2.0.txt，不改标 BSD。
# 已获公开授权的本地统计 helper 另适用仓库根 MIT LICENSE（../../../../LICENSE）。
# 修改说明：补固定来源、双许可、归属和范围；修正统计同值与行分配的注释，保留执行正文。
# MR 内联 HIP 检查、移动 MAX_FUSED_SIZE、改写错误文本；wrapper 增加连续化、可选统计、
# eps 默认值、B=None dtype 回退及 warps/stages override；不收录 XPU/NPU、forward/autograd。
# 一个 Triton 定义/launch 不等于只有一个设备 kernel：wrapper 还执行 Torch sum 与 dtype 转换；
# 缺失任一统计时重新计算二者，Torch 统计 helper 也会执行设备运算。
# 本例没有提取 Unsloth RMSNorm 或 Triton tutorial，不把其适配条款自动扩大到 LayerNorm。
# llm.c/arXiv 保留为原公式参考链接，不复制其文档；原 Devices 元数据不是设备或 CI 验收。

import math

import torch
import triton
import triton.language as tl

# --- inlined utils (upstream liger_kernel/ops/utils.py) ---

MAX_FUSED_SIZE = 65536


def calculate_settings(n):
    """Upstream heuristic: BLOCK_SIZE must cover a whole row; num_warps grows with it.

    num_warps is only a default here — the wrapper accepts an override so a bench can
    sweep it (the upstream values were tuned on NVIDIA hardware).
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


def compute_mean_rstd(X, eps):
    """用 Torch 重建 forward 统计的数学表达式和存储 dtype，不调用本地 Triton forward。

    FP32 计算后转换到 X.dtype，与公开 forward 的统计存储 dtype 策略一致；
    Torch 与 Triton 的归约顺序/rsqrt 实现可能不同，不保证逐位相同。
    本地只有 backward 的 Triton 定义，不表示该 helper 不执行其他设备运算。
    """
    X_f32 = X.float()
    mean = X_f32.mean(-1)
    X_centered = X_f32 - mean.unsqueeze(-1)
    var = (X_centered * X_centered).mean(-1)
    rstd = torch.rsqrt(var + eps)
    return mean.to(X.dtype), rstd.to(X.dtype)


@triton.jit
def _layer_norm_backward_kernel(
    X_ptr,  # pointer to input, shape (n_rows, n_cols)
    stride_x,  # stride of each row in input
    W_ptr,  # pointer to weights, shape (n_cols,)
    Mean_ptr,  # pointer to mean, shape (n_rows,)
    stride_mean,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (n_rows,)
    stride_rstd,  # stride of each row in rstd
    DX_ptr,  # pointer to input grad, shape (n_rows, n_cols)
    stride_dx,  # stride of each row in input grad
    DW_ptr,  # pointer to weights grad, shape (n_cols,)
    stride_dw,  # stride of each row in weights grad
    DB_ptr,  # pointer to bias grad, shape (n_cols,)
    stride_db,  # stride of each row in bias grad
    DY_ptr,  # pointer to output grad, shape (n_rows, n_cols)
    stride_dy,  # stride of each row in output grad
    n_rows,
    n_cols,
    rows_per_program: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    References:
    https://arxiv.org/abs/1607.06450
    https://github.com/karpathy/llm.c/blob/master/doc/layernorm/layernorm.md
    """
    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = min((row_block_id + 1) * rows_per_program, n_rows)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    dW_row = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
    db_row = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)

    # Pre-load weights once (same optimization as forward pass)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    w_f32 = w.to(tl.float32)

    for row_idx in range(row_start, row_end):
        # Calculate pointers for this specific row
        row_X_ptr = X_ptr + row_idx * stride_x
        row_DX_ptr = DX_ptr + row_idx * stride_dx
        row_DY_ptr = DY_ptr + row_idx * stride_dy
        row_Mean_ptr = Mean_ptr + row_idx * stride_mean
        row_RSTD_ptr = RSTD_ptr + row_idx * stride_rstd

        # Load data for this row
        x = tl.load(row_X_ptr + cols, mask=mask, other=0.0)
        dy = tl.load(row_DY_ptr + cols, mask=mask, other=0.0)
        mean = tl.load(row_Mean_ptr)
        rstd = tl.load(row_RSTD_ptr)

        # Convert to fp32 for numerical stability
        x_f32 = x.to(tl.float32)
        dy_f32 = dy.to(tl.float32)
        mean_f32 = mean.to(tl.float32)
        rstd_f32 = rstd.to(tl.float32)

        # Compute backward pass for this row
        x_hat = (x_f32 - mean_f32) * rstd_f32
        wdy = w_f32 * dy_f32
        c1 = tl.sum(x_hat * wdy, axis=0) / n_cols
        c2 = tl.sum(wdy, axis=0) / n_cols
        dx = (wdy - (x_hat * c1 + c2)) * rstd_f32

        # Store input gradient
        tl.store(row_DX_ptr + cols, dx, mask=mask)

        # Accumulate weight and bias gradients for this thread block's assigned rows
        dw = dy_f32 * x_hat
        db = dy_f32
        dW_row += dw
        db_row += db

    tl.store(DW_ptr + row_block_id * stride_dw + cols, dW_row, mask=mask)
    tl.store(DB_ptr + row_block_id * stride_db + cols, db_row, mask=mask)


def layer_norm_backward(dY, X, W, B, Mean=None, RSTD=None, eps=1e-6, num_warps=None, num_stages=None):
    """Launch _layer_norm_backward_kernel and return (DX, DW, DB).

    Mean / RSTD normally come from the forward kernel; when omitted they are recomputed
    with torch (see compute_mean_rstd) so this package stays single-kernel.
    num_warps / num_stages default to the upstream heuristic and Triton's own default.
    """
    shape = dY.shape
    dim = shape[-1]
    # Upstream applies @ensure_contiguous on the autograd Function; done explicitly here.
    dY = dY.contiguous().view(-1, dim)
    X = X.contiguous().view(-1, dim)
    W = W.contiguous()
    n_rows, n_cols = dY.shape

    sm_count = 1
    if X.device.type == "cuda":
        sm_count = torch.cuda.get_device_properties(X.device).multi_processor_count

    # fp32 for numerical stability especially.
    _DW = torch.empty((sm_count, n_cols), dtype=torch.float32, device=W.device)
    _DB = torch.empty((sm_count, n_cols), dtype=torch.float32, device=W.device)

    # Calculate optimal block size and warp configuration
    BLOCK_SIZE, default_warps = calculate_settings(n_cols)
    if num_warps is None:
        num_warps = default_warps
    if n_cols > BLOCK_SIZE:
        raise RuntimeError(f"Feature dimension {n_cols} exceeds maximum supported size of {BLOCK_SIZE}.")
    rows_per_program = math.ceil(n_rows / sm_count)
    grid = (sm_count, )

    if Mean is None or RSTD is None:
        Mean, RSTD = compute_mean_rstd(X, eps)
    Mean = Mean.contiguous().view(-1)
    RSTD = RSTD.contiguous().view(-1)

    # Allocate gradient tensors
    DX = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)

    kernel_args = {"num_warps": num_warps}
    if num_stages is not None:
        kernel_args["num_stages"] = num_stages

    # 每个 program 按 rows_per_program 处理一组行；grid=(sm_count,)，不是一行一 program。
    _layer_norm_backward_kernel[grid](
        X,
        X.stride(0),
        W,
        Mean,
        Mean.stride(0),
        RSTD,
        RSTD.stride(0),
        DX,
        DX.stride(0),
        _DW,
        _DW.stride(0),
        _DB,
        _DB.stride(0),
        dY,
        dY.stride(0),
        n_rows,
        n_cols,
        rows_per_program=rows_per_program,
        BLOCK_SIZE=BLOCK_SIZE,
        **kernel_args,
    )

    DX = DX.view(*shape)
    DW = _DW.sum(dim=0).to(W.dtype)
    DB = _DB.sum(dim=0).to(B.dtype if B is not None else W.dtype)

    return DX, DW, DB
