# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 实例：topk_backward_triton_triton_kernels
# 内核：_topk_backward；DSL：Triton (triton.language)；算法：Top-K Selection
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/topk_backward_triton_triton_kernels/source.py
# 公开对照：triton-lang/triton @ a1afb13b3be67593717bad636d18d5ac70ecd857
# 许可全文：../licenses/Triton-Tutorial-MIT.txt；内部新增适配另适用仓库根 MIT。
# 修改通知：补具体版权、许可和来源，中文化说明；保留固定 MR 执行正文。
"""公开 triton_kernels 的 Top-K backward 提取及本地 wrapper。

公开对照路径：
  python/triton_kernels/triton_kernels/topk_details/_topk_backward.py
  python/triton_kernels/triton_kernels/topk.py
公开固定版本有 active k 向上取整及 active load/store mask，本地没有这些改动；
保留直接 tl.arange(0,N_EXPTS_ACT)，不补公开修复，不声称原样或任意 k 安全。
本地 wrapper 由 x.shape 取行数、NRows=None、显式 num_warps；公开接口另接收
动态 n_rows 并检查 dy_vals 的末维。此对照不是历史提取 SHA。

输入 logits x 为 (n_rows,n_expts)，y_indx/dy_vals 为 (n_rows,k)。选中 logits
转 FP32 重算 softmax；True 分支写 y*(dy-sum(y*dy))，False 分支写 dy。
保留 False 分支前的 softmax/归约正文；先清零所有输出，再 barrier 后 scatter。
合法且每行不重复的 indices 是原调用前提；不扩大重复/非法 index、非2的幂 k、
任意布局、调度或设备保证。只收录本内核和 wrapper，不收录 forward、Tensor、
SparseMatrix、autograd 或 distributed plumbing，不代表完整 MoE 或 CI 验收。
"""

import torch

import triton

import triton.language as tl


@triton.jit
def _topk_backward(
    Yi,
    stride_ym,  # topk 索引行 stride
    DY,
    stride_dym,  # 输出梯度值行 stride
    X,
    stride_xm,  # 输入 logits 行 stride
    DX,
    stride_dxm,  # 输入梯度行 stride
    n_rows,
    NRows,
    n_expts_tot,
    APPLY_SOFTMAX: tl.constexpr,
    N_EXPTS_ACT: tl.constexpr,
    N_EXPTS_PAD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    if NRows is not None:
        n_rows = tl.load(NRows)
    if pid_m >= n_rows:
        return
    Yi += pid_m * stride_ym
    DY += pid_m * stride_dym
    X += pid_m * stride_xm
    DX += pid_m * stride_dxm
    offs_xn = tl.arange(0, N_EXPTS_PAD)
    offs_yn = tl.arange(0, N_EXPTS_ACT)
    mask_xn = offs_xn < n_expts_tot
    # 重算选中 logits 的 softmax；本地没有 active k mask。
    y_indx = tl.load(Yi + offs_yn)
    x = tl.load(X + y_indx)
    x = x.to(tl.float32)
    y = tl.softmax(x)
    # FP32 计算选中位置的输入梯度。
    dy = tl.load(DY + offs_yn)
    dy = dy.to(tl.float32)
    s = tl.sum(y * dy, 0)
    # 清零未选中梯度，再写选中位置。
    tl.store(DX + offs_xn, 0, mask=mask_xn)
    tl.debug_barrier()
    if APPLY_SOFTMAX:
        dx = y * (dy - s)
    else:
        dx = dy
    tl.store(DX + y_indx, dx)


def topk_backward(x, y_indx, dy_vals, k, apply_softmax=True, num_warps=4):
    """分配 dx 并启动本内核；返回与 x 同 shape/dtype 的梯度。"""
    n_rows, n_expts_tot = x.shape
    dx = torch.empty_like(x)

    N_EXPTS_ACT = k
    N_EXPTS_PAD = triton.next_power_of_2(n_expts_tot)

    grid = (n_rows, )
    _topk_backward[grid](
        y_indx,
        y_indx.stride(0),
        dy_vals,
        dy_vals.stride(0),
        x,
        x.stride(0),
        dx,
        dx.stride(0),
        n_rows,
        None,  # NRows：保留本地固定值。
        n_expts_tot,
        APPLY_SOFTMAX=apply_softmax,
        N_EXPTS_ACT=N_EXPTS_ACT,
        N_EXPTS_PAD=N_EXPTS_PAD,
        num_warps=num_warps,
    )
    return dx
