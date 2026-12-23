# SPDX-License-Identifier: BSD-2-Clause
# Liger RoPE (HuggingFace Llama/Mistral rotation) — in-place rotary embedding on q and k
# Extracted from Liger-Kernel (src/liger_kernel/ops/rope.py)
# Repo: https://github.com/linkedin/Liger-Kernel
# Branch: main
# Commit: e44a5fe
# Extracted at: 2026-07-30
#
# Instance: triton_rope_triton_liger
# Kernel: _triton_rope
# DSL: Triton (triton.language)
# Algorithm: Rotary Embedding
# Entry point: rope_apply
# Trigger: BACKWARD_PASS selects which of the kernel's two compile-time branches runs.
#   BACKWARD_PASS=False applies the rotation R(m) (the forward pass);
#   BACKWARD_PASS=True applies its transpose R(m)^T (the gradient pass, i.e. the same
#   rotation with sin negated). Both are instantiations of this one kernel, so this
#   wrapper has a single launch site and always launches _triton_rope.
# Launched kernels: _triton_rope
# Devices: PPU-ZW810E
# Test: test.py
# Bench: bench.py
#
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/triton_rope_triton_liger/source.py。
# 固定公开对照：linkedin/Liger-Kernel @ e44a5fe86d3ee00def43913329e4c4ff70c3b416，
# src/liger_kernel/ops/rope.py。
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# BSD-2-Clause 全文：../licenses/Liger-Kernel-BSD-2-Clause.txt；
# 完整真实上游 NOTICE：../licenses/Liger-Kernel-NOTICE.txt。
# 本例没有 calculate_settings、Unsloth RMSNorm 或 Triton layer-norm tutorial 提取，
# 不将其他实例的 Apache/MIT 适配条款自动扩大到本 RoPE kernel。
# 已获公开授权的本地 build_cos_sin 新增 helper 另适用仓库根 MIT LICENSE（../../../../LICENSE）。
# 修改说明：仅增加固定来源、许可、归属与范围说明；保留固定 MR 计算和 wrapper/helper 正文。
# MR 将上游 forward/backward wrapper 合并为单入口，增加 warps/stages override 和表生成 helper；
# 不收录上游 autograd Function，不声明上游整文件字节一致或已完成设备/CI 验收。
# kernel 原地修改传入的连续化缓冲区；若 transpose 后的 q/k 不连续，contiguous 会分配副本，
# 因而不能无条件保证修改调用者原存储。返回值是实际被旋转缓冲区的转置 view。
# build_cos_sin 使用本地默认 base=10000 的数学构造，不调用 Transformers 或上游版本分发。

import torch
import triton
import triton.language as tl


@triton.jit
def _triton_rope(
    q_ptr,
    q_row_stride,
    k_ptr,
    k_row_stride,
    cos,
    cos_row_stride,
    sin,
    sin_row_stride,
    sl,
    bs: tl.constexpr,
    cos_bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    pad_n_qh: tl.constexpr,
    pad_n_kh: tl.constexpr,
    pad_hd: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BACKWARD_PASS: tl.constexpr = False,
):
    # q size: (bsz, seq_len, num_q_heads, head_dim)
    # q stride: (seq_len * num_q_heads * head_dim, num_q_heads * head_dim, head_dim, 1)
    # k size: (bsz, seq_len, num_kv_heads, head_dim)
    # k stride: (seq_len * num_kv_heads * head_dim, num_kv_heads * head_dim, head_dim, 1)

    # cos size: (1, seq_len, head_dim) or (bsz, seq_len, head_dim)
    # stride: (seq_len * head_dim, head_dim, 1)
    pid = tl.program_id(0).to(tl.int64)

    # locate start address
    q_ptr = q_ptr + pid * q_row_stride
    k_ptr = k_ptr + pid * k_row_stride

    # ####################################################################
    # get the cos(mθ_{i...d/2}) and sin(mθ_{i...d/2}) for token position
    # m of this program instance
    # ####################################################################

    # 1. program instances are laid out in a 1D vector of size bsz * seq_len, which
    # effectively represents a 2D grid of size [bsz, seq_len] with seq_len dimension
    # being the fastest changing dimension. Thus we can simply do pid // sl to get the batch index
    # and pid % sl to get the sequence index.
    # 2. We only need the left half of cos and sin matrix because the right half is just
    # a clone of the left half.
    batch_idx = pid // sl
    cos_row_idx = pid % sl
    cos = cos + tl.where(
        cos_bs == 1,
        cos_row_idx * cos_row_stride,
        batch_idx * (sl * cos_row_stride) + cos_row_idx * cos_row_stride,
    )
    sin = sin + tl.where(
        cos_bs == 1,
        cos_row_idx * sin_row_stride,
        batch_idx * (sl * sin_row_stride) + cos_row_idx * sin_row_stride,
    )

    cos_offsets = tl.arange(0, pad_hd // 2)
    cos_mask = cos_offsets < hd // 2
    cos_row = tl.load(cos + cos_offsets, mask=cos_mask, other=0)
    sin_row = tl.load(sin + cos_offsets, mask=cos_mask, other=0)

    # ####################################################################
    # Load the left and right half of q and k for the current
    # program instance (i.e. for the current token) separately
    # ####################################################################
    # left half of the head
    first_half_q_offsets = tl.arange(0, pad_n_qh)[:, None] * hd + tl.arange(0, pad_hd // 2)[None, :]
    first_half_k_offsets = tl.arange(0, pad_n_kh)[:, None] * hd + tl.arange(0, pad_hd // 2)[None, :]
    first_q_mask = (tl.arange(0, pad_n_qh)[:, None] < n_qh) & (tl.arange(0, pad_hd // 2)[None, :] < hd // 2)
    first_k_mask = (tl.arange(0, pad_n_kh)[:, None] < n_kh) & (tl.arange(0, pad_hd // 2)[None, :] < hd // 2)
    q_tile_1 = tl.load(q_ptr + first_half_q_offsets, mask=first_q_mask, other=0).to(sin_row.dtype)
    k_tile_1 = tl.load(k_ptr + first_half_k_offsets, mask=first_k_mask, other=0).to(sin_row.dtype)

    # right half of the head
    second_half_q_offsets = first_half_q_offsets + (hd // 2)
    second_half_k_offsets = first_half_k_offsets + (hd // 2)
    second_q_mask = first_q_mask
    second_k_mask = first_k_mask
    q_tile_2 = tl.load(q_ptr + second_half_q_offsets, mask=second_q_mask, other=0).to(sin_row.dtype)
    k_tile_2 = tl.load(k_ptr + second_half_k_offsets, mask=second_k_mask, other=0).to(sin_row.dtype)

    if not BACKWARD_PASS:
        # y = [x1, x2] * [cos, cos] + [-x2, x1] * [sin, sin]
        new_q_tile_1 = q_tile_1 * cos_row - q_tile_2 * sin_row
        tl.store(q_ptr + first_half_q_offsets, new_q_tile_1, mask=first_q_mask)
        new_q_tile_2 = q_tile_2 * cos_row + q_tile_1 * sin_row
        tl.store(q_ptr + second_half_q_offsets, new_q_tile_2, mask=second_q_mask)

        new_k_tile_1 = k_tile_1 * cos_row - k_tile_2 * sin_row
        tl.store(k_ptr + first_half_k_offsets, new_k_tile_1, mask=first_k_mask)
        new_k_tile_2 = k_tile_2 * cos_row + k_tile_1 * sin_row
        tl.store(k_ptr + second_half_k_offsets, new_k_tile_2, mask=second_k_mask)
    else:
        # with some math, we can get:
        # dy = [dx1, dx2] * [cos, cos] + [-dx2, dx1] * [-sin, -sin]
        new_q_tile_1 = q_tile_1 * cos_row + q_tile_2 * sin_row
        tl.store(q_ptr + first_half_q_offsets, new_q_tile_1, mask=first_q_mask)
        new_q_tile_2 = q_tile_2 * cos_row - q_tile_1 * sin_row
        tl.store(q_ptr + second_half_q_offsets, new_q_tile_2, mask=second_q_mask)

        new_k_tile_1 = k_tile_1 * cos_row + k_tile_2 * sin_row
        tl.store(k_ptr + first_half_k_offsets, new_k_tile_1, mask=first_k_mask)
        new_k_tile_2 = k_tile_2 * cos_row - k_tile_1 * sin_row
        tl.store(k_ptr + second_half_k_offsets, new_k_tile_2, mask=second_k_mask)


def rope_apply(q, k, cos, sin, backward_pass=False, num_warps=None, num_stages=None):
    """Launch _triton_rope once, in place, on q and k.

    q: (bsz, n_q_head, seq_len, head_dim)
    k: (bsz, n_kv_head, seq_len, head_dim)   — n_kv_head may differ from n_q_head (GQA);
       it is read off the tensor itself, never assumed equal to n_q_head.
    cos / sin: (1, seq_len, head_dim) or (bsz, seq_len, head_dim); only the left half of
       the last dim is read, because the right half is a clone of the left.

    backward_pass=False applies the rotation (upstream rope_forward);
    backward_pass=True applies its transpose (upstream rope_backward). Upstream ships the
    two as separate wrappers that differ only in this constexpr, so they are merged here
    into a single launch path.

    num_warps / num_stages are optional overrides; omitting them reproduces upstream
    behaviour exactly (Triton's own defaults).

    Returns (q_out, k_out, cos, sin) as (bsz, n_head, seq_len, head_dim) views onto the
    same storage that was rotated in place.
    """
    # transpose it back to the physical shape because Triton looks at the physical storage
    # note: q and k are incontiguous before the transformation and will become contiguous after transpose
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)

    batch_size, seq_len, n_q_head, head_dim = q.shape
    n_kv_head = k.shape[2]
    pad_hd = triton.next_power_of_2(head_dim)
    pad_n_q_head = triton.next_power_of_2(n_q_head)
    pad_n_kv_head = triton.next_power_of_2(n_kv_head)
    # BLOCK_SIZE is a constexpr the kernel body never reads; upstream pins it to the
    # padded head count, so it is not a free tiling axis.
    BLOCK_SIZE = max(pad_n_q_head, pad_n_kv_head)

    n_row = batch_size * seq_len

    # ensure tensors passed into the kernel are contiguous. It will be no-op if they are already contiguous
    q = q.contiguous()
    k = k.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()
    cos_batch_size = cos.shape[0]

    launch_kwargs = {}
    if num_warps is not None:
        launch_kwargs["num_warps"] = num_warps
    if num_stages is not None:
        launch_kwargs["num_stages"] = num_stages

    _triton_rope[(n_row,)](
        q,
        q.stride(1),
        k,
        k.stride(1),
        cos,
        cos.stride(-2),
        sin,
        sin.stride(-2),
        seq_len,
        batch_size,
        cos_batch_size,
        n_q_head,
        n_kv_head,
        head_dim,
        pad_n_q_head,
        pad_n_kv_head,
        pad_hd,
        BLOCK_SIZE=BLOCK_SIZE,
        BACKWARD_PASS=backward_pass,
        **launch_kwargs,
    )
    return q.transpose(1, 2), k.transpose(1, 2), cos, sin


def build_cos_sin(seq_len, head_dim, device, dtype, base=10000.0, batch_size=1):
    """Build the HuggingFace Llama cos/sin tables the kernel expects.

    Both halves of the last dim carry the same d/2 frequencies (HF duplicates them);
    the kernel only ever reads the left half.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    sin = emb.sin().to(dtype).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    return cos, sin
