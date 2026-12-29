# MXFP4 + AIU matmul (reshape variant) — 5D scales
# Extracted from triton/python/test/unit/ppu/perf/03-matrix-multiplication-mxfp4-aiu.py
# 历史来源：ppu_open_source/triton，branch ppu_dev
# Commit: 7d55ea282d0cb5d24a901aa83ef58577fd29d291
# Extracted at: 2026-06-12
# Instance: block_scale_fp4_matmul_reshape_aiu_triton_basic
# Kernel: block_scale_fp4_matmul_reshape_aiu
# Licensed under the MIT license.
# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可来源、移除内部端点及性能保证，保留固定 MR 计算；私有固定根未直接核验。
# PACK_ALONG_K 参数未用于数据布局分支；保留此实际边界，不保证任意尾块或调度安全。
# 本地 lint 兼容修改：显式同名导出；未使用局部仅改名，原导入及 RHS 求值不变。
import math as math

import torch as torch

import triton

import triton.language as tl

from triton.tools.mxfp import MXFP4Tensor as MXFP4Tensor, MXScaleTensor as MXScaleTensor

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def block_scale_fp4_matmul_reshape_aiu(a_ptr, b_ptr, output_ptr, a_scale, b_scale, M, N, K, stride_sk, stride_sb,
                                       stride_sc, stride_sd: tl.constexpr, stride_am, stride_ak, stride_bk, stride_bn,
                                       stride_cm, stride_cn, VEC_SIZE: tl.constexpr, BLOCK_M: tl.constexpr,
                                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
                                       num_stages: tl.constexpr, PACK_ALONG_K: tl.constexpr,
                                       USE_2D_SCALE_LOAD: tl.constexpr):
    """5D scale 布局 [dim//128, K//128, 32, 4, 4]；保留两种加载分支。"""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    _unused_offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    _unused_offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    BLOCK_K_PACKED: tl.constexpr = BLOCK_K // 2

    offs_sm = (pid_m * (BLOCK_M // 128) + tl.arange(0, BLOCK_M // 128))
    offs_sn = (pid_n * (BLOCK_N // 128) + tl.arange(0, BLOCK_N // 128))

    if USE_2D_SCALE_LOAD:
        offs_inner = tl.arange(0, (BLOCK_K // 128) * 32 * 4 * 4)
        a_scale_ptr = a_scale + offs_sm[:, None] * stride_sk + offs_inner[None, :]
        b_scale_ptr = b_scale + offs_sn[:, None] * stride_sk + offs_inner[None, :]
    else:
        offs_sk = tl.arange(0, (BLOCK_K // 128))
        offs_sc = tl.arange(0, 32)
        offs_sd = tl.arange(0, 4)
        a_scale_ptr = a_scale + (offs_sm[:, None, None, None, None] * stride_sk + offs_sk[None, :, None, None, None] *
                                 stride_sb + offs_sc[None, None, :, None, None] * stride_sc +
                                 offs_sd[None, None, None, :, None] * stride_sd + offs_sd[None, None, None, None, :])
        b_scale_ptr = b_scale + (offs_sn[:, None, None, None, None] * stride_sk + offs_sk[None, :, None, None, None] *
                                 stride_sb + offs_sc[None, None, :, None, None] * stride_sc +
                                 offs_sd[None, None, None, :, None] * stride_sd + offs_sd[None, None, None, None, :])

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=output_ptr.dtype.element_ty)

    offs_am_aiu = (pid_m * BLOCK_M)
    offs_bn_aiu = (pid_n * BLOCK_N)
    offs_k_aiu = 0

    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=num_stages):
        a = tl.aiu_load(a_ptr, (offs_am_aiu, offs_k_aiu), (BLOCK_M, BLOCK_K_PACKED), (M, K // 2), tl.uint8, (1, 0))
        b = tl.aiu_load(b_ptr, (offs_k_aiu, offs_bn_aiu), (BLOCK_K_PACKED, BLOCK_N), (K // 2, N), tl.uint8, (0, 1))

        scale_a = tl.load(a_scale_ptr)
        scale_b = tl.load(b_scale_ptr)

        if USE_2D_SCALE_LOAD:
            scale_a = scale_a.reshape(BLOCK_M // 128, BLOCK_K // 128, 32, 4, 4)
            scale_b = scale_b.reshape(BLOCK_N // 128, BLOCK_K // 128, 32, 4, 4)

        scale_a = scale_a.trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // 32)
        scale_b = scale_b.trans(0, 3, 2, 1, 4).reshape(BLOCK_N, BLOCK_K // 32)
        accumulator = tl.dot_scaled(a, scale_a, "e2m1", b, scale_b, "e2m1", accumulator)

        offs_k_aiu += BLOCK_K_PACKED
        a_scale_ptr += BLOCK_K // 128 * stride_sb
        b_scale_ptr += BLOCK_K // 128 * stride_sb
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    output_ptrs = output_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(output_ptrs, accumulator, mask=c_mask)
