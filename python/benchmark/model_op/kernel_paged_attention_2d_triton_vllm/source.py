# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Authors:
#  - Burkhard Ringlein <ngl@zurich.ibm.com>
#  - Jan van Lunteren <jvl@zurich.ibm.com>
#  - Chih-Chieh Yang <chih.chieh.yang@ibm.com>
#  - Thomas Parnell <tpa@zurich.ibm.com>
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/kernel_paged_attention_2d_triton_vllm/source.py
# 固定公开对照：vllm-project/vllm @ 51a99565c398c8320de8131e07731c75c52eb87c
# 对照路径：vllm/v1/attention/ops/chunked_prefill_paged_decode.py
# 原 MR 仅记录 main，不声明上述公开对照就是历史提取 SHA。
# 完整 Apache-2.0 许可见 ../licenses/Apache-2.0.txt；沿用固定完整 tree 的无 NOTICE 证据。
# 修改通知：增加固定来源、公开作者及许可说明，保留固定 MR kernel/helper/wrapper 执行正文。
# MR 内联 FP8 常量，固定 e4m3fn 而非 current_platform.fp8_dtype()；改写为 decode-only wrapper，
# 增加 BLOCK_SIZE_OVERRIDE/num_warps，不收录 prefill、ROCm custom dispatch、物理地址表转换或缓存更新。
# 未设 override 只复用公开 tile 启发式，不等于上游完整 wrapper；不声称整文件字节一致。
# 逻辑 token 可跨物理 page，但 block-table 和 K/V 加载在序列尾部 mask 之前；调用者仍须提供
# 可访问的表项和 cache 容量，不保证任意尾部、非连续映射或非法/过大调度安全。
# 保留 ALiBi/sliding-window/sinks/query-length filter/FP8 分支，不等于这些分支已经验证；
# FP8 路径仍使用原 tl.load scale 参数约定，不修复或保证 Python scalar 与指针的兼容。
# 输出由调用者预分配，wrapper 返回 None；原 B200 元数据不表示设备兼容或 CI 验收。
# 实例：kernel_paged_attention_2d_triton_vllm；算法：Paged KV Decode Attention。

import torch
import triton
import triton.language as tl

# 内联 FP8 常量。
FP8_DTYPE = torch.float8_e4m3fn
_fp8_info = torch.finfo(FP8_DTYPE)
FP8_MIN = _fp8_info.min
FP8_MAX = _fp8_info.max


@triton.jit
def cdiv_fn(x, y):
    return (x + y - 1) // y


# 2D grid：sequence × KV head。
@triton.jit
def kernel_paged_attention_2d(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, num_kv_heads, head_size // x, blk_size, x]
    value_cache_ptr,  # [num_blks, num_kv_heads, head_size, blk_size]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    scale,  # float32
    k_scale,  # float32
    v_scale,  # float32
    out_scale_inv,
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    num_queries_per_kv_padded: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int，原约定等于 head_size
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int，原约定等于 head_size
    BLOCK_SIZE: tl.constexpr,  # int
    PHYSICAL_BLOCK_SIZE: tl.constexpr,  # int
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int，须为2的幂
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    x: tl.constexpr,  # int
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.int64,  # int
    stride_k_cache_4: tl.int64,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.int64,  # int
    filter_by_query_len: tl.constexpr,  # bool
    query_start_len_ptr,  # [num_seqs+1]
    USE_SINKS: tl.constexpr,  # bool
    USE_FP8: tl.constexpr,
    FP8_MIN: tl.constexpr = FP8_MIN,
    FP8_MAX: tl.constexpr = FP8_MAX,
):
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    if filter_by_query_len:
        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index
        if cur_batch_query_len > 1:
            return
    else:
        cur_batch_in_all_start_index = seq_idx

    query_head_idx = kv_head_idx * num_queries_per_kv + tl.arange(
        0, num_queries_per_kv_padded
    )

    query_offset = (
        cur_batch_in_all_start_index * query_stride_0
        + query_head_idx[:, None] * query_stride_1
    )

    head_mask = query_head_idx < (kv_head_idx + 1) * num_queries_per_kv
    head_mask = head_mask & (query_head_idx < num_query_heads)

    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

    # Q：(num_queries_per_kv, HEAD_SIZE)。
    Q = tl.load(
        query_ptr + query_offset + tl.arange(0, HEAD_SIZE_PADDED)[None, :],
        mask=dim_mask[None, :] & head_mask[:, None],
        other=0.0,
    )

    block_table_offset = seq_idx * block_table_stride

    if not USE_SINKS:
        M = tl.full([num_queries_per_kv_padded], float("-inf"), dtype=tl.float32)
        L = tl.zeros([num_queries_per_kv_padded], dtype=tl.float32)
    else:
        M = tl.load(
            sink_ptr + query_head_idx,
            mask=head_mask,
            other=float("-inf"),
        ).to(dtype=tl.float32)
        L = tl.where(float("-inf") < M, 1.0, 0.0)

    acc = tl.zeros([num_queries_per_kv_padded, HEAD_SIZE_PADDED], dtype=tl.float32)

    seq_len = tl.load(seq_lens_ptr + seq_idx)

    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_head_idx, mask=head_mask, other=0.0
        )

    num_blocks = cdiv_fn(seq_len, BLOCK_SIZE)

    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    for j in range(0, num_blocks):
        start_n = j * BLOCK_SIZE
        # 逻辑 tile 中每 token 单独映射到物理 page 和内部偏移。
        abs_token_idx = start_n + offs_n
        l_block_idx = abs_token_idx // PHYSICAL_BLOCK_SIZE
        # 保留原无序列尾部 mask 的 block-table 加载。
        p_block_idx = tl.load(block_tables_ptr + block_table_offset + l_block_idx)
        internal_offsets = abs_token_idx % PHYSICAL_BLOCK_SIZE

        # K 的5D寻址。
        k_offset = (
            p_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_1
            + (offs_d[:, None] // x) * stride_k_cache_2
            + internal_offsets[None, :] * stride_k_cache_3
            + (offs_d[:, None] % x) * stride_k_cache_4
        )

        # V 的4D寻址，slot 为最内层。
        v_offset = (
            p_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_1
            + offs_d[None, :] * stride_v_cache_2
            + internal_offsets[:, None] * stride_v_cache_3
        )

        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )

        if K_load.dtype.is_fp8():
            K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype)
        else:
            K = K_load

        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )

        if V_load.dtype.is_fp8():
            V = (V_load.to(tl.float32) * tl.load(v_scale)).to(Q.dtype)
        else:
            V = V_load

        seq_offset = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        boundary = tl.full([BLOCK_SIZE], seq_len, dtype=tl.int32)
        seq_mask = seq_offset[None, :] < boundary

        # 先 dot，后在 attention score 上应用序列 mask。
        qk = scale * tl.dot(Q, K)
        S = tl.where(head_mask[:, None] & seq_mask, qk, float("-inf"))

        context_len = seq_len - 1

        if SLIDING_WINDOW > 0:
            S = tl.where((context_len - seq_offset) < SLIDING_WINDOW, S, -10000)

        if USE_ALIBI_SLOPES:
            S += alibi_slope[:, None] * (seq_offset - context_len)

        m_j = tl.maximum(M, tl.max(S, axis=1))

        p = tl.exp(S - m_j[:, None])
        p = tl.where(m_j[:, None] == float("-inf"), 0.0, p)

        l_j = tl.sum(p, axis=1)

        alpha = tl.exp(M - m_j)
        alpha = tl.where(float("-inf") == M, 0.0, alpha)

        acc = acc * alpha[:, None]

        L = L * alpha + l_j
        M = m_j

        acc += tl.dot(p.to(V.dtype), V)

    acc = acc / (L[:, None] + 1e-10)
    if USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    output_offset = (
        cur_batch_in_all_start_index * output_stride_0
        + query_head_idx * output_stride_1
    )

    tl.store(
        output_ptr + output_offset[:, None] + tl.arange(0, HEAD_SIZE_PADDED)[None, :],
        acc,
        mask=dim_mask[None, :] & head_mask[:, None],
    )


def paged_decode_attention(
    query: torch.Tensor,  # [num_seqs, num_query_heads, head_size]
    output: torch.Tensor,  # [num_seqs, num_query_heads, head_size]
    key_cache: torch.Tensor,  # [num_blks, num_kv_heads, head_size//x, blk_size, x]
    value_cache: torch.Tensor,  # [num_blks, num_kv_heads, head_size, blk_size]
    block_table: torch.Tensor,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens: torch.Tensor,  # [num_seqs]
    num_kv_heads: int,
    sm_scale: float = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    alibi_slopes: torch.Tensor = None,
    sliding_window: int = 0,
    kv_cache_dtype: str = "auto",
    output_scale: float = None,
    query_start_loc: torch.Tensor = None,
    sinks: torch.Tensor = None,
    num_warps: int = 4,
    BLOCK_SIZE_OVERRIDE: int = None,
):
    """固定 MR 的 decode-only wrapper，保留 GQA 和可选分支，不表示已验证。"""
    if sm_scale is None:
        sm_scale = 1.0 / (query.shape[2] ** 0.5)

    if sliding_window is None or sliding_window <= 0:
        sliding_window = 0

    num_seqs = len(seq_lens)
    num_query_heads = query.shape[1]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size = query.shape[2]
    block_size = value_cache.shape[3]

    # 保留 uint8 存储到 FP8 dtype 的 reinterpret view。
    if "fp8" in kv_cache_dtype:
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            target_dtype = FP8_DTYPE
        elif kv_cache_dtype == "fp8_e5m2":
            target_dtype = torch.float8_e5m2
        else:
            raise ValueError(f"Unsupported FP8 kv_cache_dtype {kv_cache_dtype}")
        key_cache = key_cache.view(target_dtype)
        value_cache = value_cache.view(target_dtype)

    num_queries_per_kv_padded = max(triton.next_power_of_2(num_queries_per_kv), 16)

    use_alibi_slopes = alibi_slopes is not None
    filter_by_query_len = query_start_loc is not None

    MAX_TRITON_BLOCK_SIZE = 128
    is_pow2 = block_size > 0 and (block_size & (block_size - 1) == 0)
    TRITON_BLOCK_SIZE = min(block_size, MAX_TRITON_BLOCK_SIZE) if is_pow2 else 32
    # MR 增加实际生效的逻辑 tile override，保留原 or 回退；未设置只复用公开启发式。
    # 可跨物理 page 的寻址不保证任意调度或尾部存储均合法，不改原加载/资源限制。
    TRITON_BLOCK_SIZE = BLOCK_SIZE_OVERRIDE or TRITON_BLOCK_SIZE

    processed_block_table = block_table.to(torch.int32)

    grid = (num_seqs, num_kv_heads)

    kernel_paged_attention_2d[grid](
        output_ptr=output,
        query_ptr=query,
        key_cache_ptr=key_cache,
        value_cache_ptr=value_cache,
        sink_ptr=sinks,
        block_tables_ptr=processed_block_table,
        seq_lens_ptr=seq_lens,
        alibi_slopes_ptr=alibi_slopes,
        scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        out_scale_inv=1.0 / output_scale if output_scale is not None else 1.0,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        num_queries_per_kv_padded=num_queries_per_kv_padded,
        block_table_stride=processed_block_table.stride(0),
        query_stride_0=query.stride(0),
        query_stride_1=query.stride(1),
        output_stride_0=output.stride(0),
        output_stride_1=output.stride(1),
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
        PHYSICAL_BLOCK_SIZE=block_size,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
        USE_ALIBI_SLOPES=use_alibi_slopes,
        SLIDING_WINDOW=sliding_window,
        x=key_cache.shape[4],
        stride_k_cache_0=key_cache.stride(0),
        stride_k_cache_1=key_cache.stride(1),
        stride_k_cache_2=key_cache.stride(2),
        stride_k_cache_3=key_cache.stride(3),
        stride_k_cache_4=key_cache.stride(4),
        stride_v_cache_0=value_cache.stride(0),
        stride_v_cache_1=value_cache.stride(1),
        stride_v_cache_2=value_cache.stride(2),
        stride_v_cache_3=value_cache.stride(3),
        filter_by_query_len=filter_by_query_len,
        query_start_len_ptr=query_start_loc,
        USE_SINKS=sinks is not None,
        USE_FP8=output_scale is not None,
        num_warps=num_warps,
    )
