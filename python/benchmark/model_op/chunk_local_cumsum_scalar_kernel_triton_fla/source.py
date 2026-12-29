# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/chunk_local_cumsum_scalar_kernel_triton_fla/source.py。
# 修改说明：增加完整公开对照、版权与许可路径；保留固定 MR 的内核和定长 wrapper 正文。
# 公开对照：15bab370c7bf372feee445a81dc30f9ca7454786，fla/ops/utils/cumsum.py。
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# 上游 MIT 全文：../licenses/flash-linear-attention-MIT.txt。
# 对照范围：保留选定内核计算正文；MR 移除了缓存 autotune/heuristics，改写定长 wrapper，不声称整文件字节一致。
# 原注释行号属于上游对照；本地 wrapper 不接收 cu_seqlens，传该关键字会被 Python 拒绝。
# SPDX-License-Identifier: MIT
# Chunk-local cumulative sum of a scalar gate sequence
# Extracted from flash-linear-attention (fla/ops/utils/cumsum.py)
#   kernel     :32-71  (@triton.jit(do_not_specialize=['T']))
#   autotune   :24-31   num_warps in {1, 2, 4, 8}, key=['B','H','BT','IS_VARLEN','REVERSE']
#   heuristics :20-23   HAS_SCALE / IS_VARLEN derived from scale / cu_seqlens being None
#   wrapper    :252 chunk_local_cumsum_scalar, launch :273-286
# Repo: https://github.com/fla-org/flash-linear-attention
# Commit: 15bab370
#
# Instance: chunk_local_cumsum_scalar_kernel_triton_fla
# Kernel: chunk_local_cumsum_scalar_kernel
# DSL: Triton (triton.language)
# Entry point: chunk_local_cumsum_scalar
# Trigger: direct launch via chunk_local_cumsum_scalar; the production path is
#   REVERSE=False, HAS_SCALE=False, IS_VARLEN=False, HEAD_FIRST=False -- what every
#   fixed-length caller reaches (e.g. log_linear_attn/chunk.py:1630 with chunk_size=BT)
# Launched kernels: chunk_local_cumsum_scalar_kernel
# Algorithm: Chunk Local Cumsum
# Devices: 来源 MR 标注的 NVIDIA Blackwell 数据中心卡
#
# Why this is its own instance: this is a shared FLA utility -- ~15 ops call it
# (gated_delta_rule, gla, gsa, kda, simple_gla, comba, mesa_net, gdn2, gated_oja_rule,
# log_linear_attn, ...) -- and chunkwise_fwd_kernel_triton_fla declares and runs it as
# a prep stage, but every record was attributed to chunkwise_fwd_kernel, so it had no
# owner (rule S1). The extraction that copied it also dropped upstream's
# @triton.autotune over num_warps, turning a knob upstream explicitly tunes into
# Triton's default 4.
#
# BT is NOT a tiling axis. It is the chunk length, i.e. a workload parameter: the
# prefix sum restarts at every multiple of BT, so changing BT changes the output
# values and the chunk partition the downstream state-passing stage depends on. It
# happens to look like a block size because it is a tl.constexpr tile extent, but
# tl.cumsum spans the whole block and the grid tiles T by exactly BT, so block == chunk
# by construction. Every FLA caller passes chunk_size=64 and upstream asserts it is a
# power of two.
#
# Changes vs upstream:
#   - @triton.autotune and @triton.heuristics removed (extraction convention);
#     HAS_SCALE / IS_VARLEN are computed in the wrapper exactly as the heuristics did,
#     and num_warps / num_stages become wrapper arguments (num_warps defaults to
#     Triton's 4 rather than being autotuned -- bench.py sweeps upstream's whole list);
#   - the varlen path needs prepare_chunk_indices, which lives in another upstream
#     module; this instance keeps the fixed-length path only (IS_VARLEN=False) and the
#     wrapper rejects cu_seqlens rather than silently mis-tiling.
# The @triton.jit body itself is untouched.

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    if HEAD_FIRST:
        p_s = tl.make_block_ptr(s + bos * H + i_h * T, (T, ), (1, ), (i_t * BT, ), (BT, ), (0, ))
        p_o = tl.make_block_ptr(o + bos * H + i_h * T, (T, ), (1, ), (i_t * BT, ), (BT, ), (0, ))
    else:
        p_s = tl.make_block_ptr(s + bos * H + i_h, (T, ), (H, ), (i_t * BT, ), (BT, ), (0, ))
        p_o = tl.make_block_ptr(o + bos * H + i_h, (T, ), (H, ), (i_t * BT, ), (BT, ), (0, ))
    b_s = tl.load(p_s, boundary_check=(0, )).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    if REVERSE:
        b_z = tl.sum(b_s, axis=0)
        b_o = -b_o + b_z[None] + b_s
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, ))


def chunk_local_cumsum_scalar(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    head_first: bool = False,
    output_dtype: torch.dtype = torch.float,
    num_warps: int = None,
    num_stages: int = None,
) -> torch.Tensor:
    """Chunk-local prefix sum of a scalar gate.

    g: [B, T, H] (head_first=False) or [B, H, T] (head_first=True).
    Returns a tensor of the same shape whose prefix sum restarts every chunk_size
    tokens. Fixed-length only -- the varlen path needs upstream's
    prepare_chunk_indices and is out of scope for this instance.
    """
    if head_first:
        B, H, T = g.shape
    else:
        B, T, H = g.shape
    assert chunk_size == 2**(chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    BT = chunk_size
    NT = triton.cdiv(T, BT)
    out = torch.empty_like(g, dtype=output_dtype or g.dtype)
    grid = (NT, B * H)
    chunk_local_cumsum_scalar_kernel[grid](
        s=g,
        o=out,
        scale=scale,
        cu_seqlens=None,
        chunk_indices=None,
        T=T,
        B=B,
        H=H,
        BT=BT,
        REVERSE=reverse,
        HAS_SCALE=scale is not None,  # upstream's @triton.heuristics, inlined
        IS_VARLEN=False,
        HEAD_FIRST=head_first,
        **{k: v
           for k, v in (("num_warps", num_warps), ("num_stages", num_stages))
           if v is not None},
    )
    return out
