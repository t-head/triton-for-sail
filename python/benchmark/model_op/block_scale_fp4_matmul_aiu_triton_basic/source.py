# MXFP4 + AIU matmul (flat-scale variant)
# Extracted from triton/python/test/unit/ppu/perf/03-matrix-multiplication-mxfp4-aiu.py
# 历史来源：ppu_open_source/triton，branch ppu_dev
# Commit: 7d55ea282d0cb5d24a901aa83ef58577fd29d291
# Extracted at: 2026-06-12
# Instance: block_scale_fp4_matmul_aiu_triton_basic
# Kernel: block_scale_fp4_matmul_aiu
# Licensed under the MIT license.
# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可来源、删除内部端点，保留固定 MR 执行正文；历史私有根未直接查证。
# MXFP4Tensor/MXScaleTensor 仅 imports；未收录其实现，不保证非整块/任意布局安全。
# 本地 lint 兼容修改：显式同名导出，保留原导入初始化与模块名称。
import math as math

import torch as torch

import triton

import triton.language as tl

from triton.tools.mxfp import MXFP4Tensor as MXFP4Tensor, MXScaleTensor as MXScaleTensor

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def block_scale_fp4_matmul_aiu(
        a_ptr, b_ptr, output_ptr,
        a_scale, b_scale,
        M, N, K,
        stride_scale,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        VEC_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        num_stages: tl.constexpr, PACK_ALONG_K: tl.constexpr):
    """数据用 AIU load，flat scales 用未加 mask 的 tl.load。"""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))
    PACKING_ALONG_M_N: tl.constexpr = 1 if PACK_ALONG_K else 2
    BLOCK_K_PACKED: tl.constexpr = BLOCK_K // 2 if PACK_ALONG_K else BLOCK_K

    offs_scale_k = tl.arange(0, BLOCK_K // VEC_SIZE)
    if a_scale is not None:
        a_scale_ptr = a_scale + offs_am[:, None] * stride_scale + offs_scale_k[None, :]
    if b_scale is not None:
        b_scale_ptr = b_scale + offs_bn[:, None] * stride_scale + offs_scale_k[None, :]

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=output_ptr.dtype.element_ty)

    offs_am_aiu = (pid_m * (BLOCK_M // PACKING_ALONG_M_N))
    offs_bn_aiu = (pid_n * (BLOCK_N // PACKING_ALONG_M_N))
    offs_k_aiu = 0

    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=num_stages):
        a = tl.aiu_load(a_ptr, (offs_am_aiu, offs_k_aiu), (BLOCK_M // PACKING_ALONG_M_N, BLOCK_K_PACKED),
                        (M, K // 2), tl.uint8, (1, 0))
        b = tl.aiu_load(b_ptr, (offs_k_aiu, offs_bn_aiu), (BLOCK_K_PACKED, BLOCK_N // PACKING_ALONG_M_N),
                        (K // 2, N), tl.uint8, (0, 1))

        if a_scale is not None:
            scale_a = tl.load(a_scale_ptr)
        else:
            scale_a = None
        if b_scale is not None:
            scale_b = tl.load(b_scale_ptr)
        else:
            scale_b = None
        accumulator = tl.dot_scaled(a, scale_a, "e2m1", b, scale_b, "e2m1", accumulator, lhs_k_pack=PACK_ALONG_K,
                                    rhs_k_pack=PACK_ALONG_K)
        offs_k_aiu += BLOCK_K_PACKED
        if a_scale is not None:
            a_scale_ptr += BLOCK_K // VEC_SIZE
        if b_scale is not None:
            b_scale_ptr += BLOCK_K // VEC_SIZE
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    output_ptrs = output_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(output_ptrs, accumulator, mask=c_mask)
