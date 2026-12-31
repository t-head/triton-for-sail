# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/kernel_paged_attention_2d_triton_vllm/test.py
# 已获公开授权的内部新增独立 Torch 数学参考测试，仓库根许可见 ../../../../LICENSE。
# 被测 source 的 Apache-2.0、vLLM contributors 和四位公开作者归属另见 source.py。
# 修改通知：仅增加固定来源、许可和范围说明，并将参考说明及参数注释改为中文；保留执行正文。
# 保留六个 fp16 CUDA 参数项、seed=0、x=8、独立 FP32 gather/matmul/softmax 参考和原1e-2容差。
# 测试仅使用默认 tile、等长完整物理块、连续页表和预分配 output；cache 多分配4块，
# 页表没有 benchmark 的额外 tile 容量，不据此保证任意尾部、映射或 override 安全。
# 不覆盖 FP8、ALiBi、sliding-window、sinks、query-length filter、非2的幂 page 或 benchmark 大 shape。
# 保留固定原测试已有 pytest.main，不是本次新增入口；不追加 skip/xfail/rerun，未执行或验收。
import torch
import pytest
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import paged_decode_attention

TARGET_KERNEL = "kernel_paged_attention_2d"


def reference_paged_decode_attention(query, key_cache, value_cache, block_table, seq_lens, num_kv_heads, sm_scale):
    """独立 Torch FP32 paged decode attention 参考，支持 GQA。

    key_cache:   [num_blks, num_kv_heads, head_size//x, blk_size, x]
    value_cache: [num_blks, num_kv_heads, head_size, blk_size]
    block_table: [num_seqs, max_num_blocks]
    """
    num_seqs = query.shape[0]
    num_query_heads = query.shape[1]
    head_size = query.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    block_size = value_cache.shape[3]
    x = key_cache.shape[4]

    output = torch.zeros_like(query, dtype=torch.float32)

    for s in range(num_seqs):
        seq_len = seq_lens[s].item()
        k_gathered = torch.zeros(seq_len, num_kv_heads, head_size, device=query.device, dtype=torch.float32)
        v_gathered = torch.zeros(seq_len, num_kv_heads, head_size, device=query.device, dtype=torch.float32)

        for t in range(seq_len):
            block_idx = t // block_size
            offset_in_block = t % block_size
            physical_block = block_table[s, block_idx].item()
            for kv_h in range(num_kv_heads):
                for d in range(head_size):
                    d_outer = d // x
                    d_inner = d % x
                    k_gathered[t, kv_h, d] = key_cache[physical_block, kv_h, d_outer, offset_in_block, d_inner].float()
                v_gathered[t, kv_h, :] = value_cache[physical_block, kv_h, :, offset_in_block].float()

        for qh in range(num_query_heads):
            kv_h = qh // num_queries_per_kv
            q_vec = query[s, qh].float()
            k_mat = k_gathered[:, kv_h, :]
            v_mat = v_gathered[:, kv_h, :]
            scores = torch.matmul(k_mat, q_vec) * sm_scale
            attn_weights = torch.softmax(scores, dim=0)
            output[s, qh] = torch.matmul(attn_weights.unsqueeze(0), v_mat).squeeze(0)

    return output


@pytest.mark.parametrize(
    "num_seqs,seq_len,num_query_heads,num_kv_heads,head_size,block_size",
    [(2, 64, 4, 4, 64, 16),  # MHA
     (2, 128, 8, 2, 64, 16),  # GQA
     (1, 32, 4, 2, 64, 16),  # 单序列
     (4, 64, 16, 4, 64, 16),  # 较大头数
     (2, 96, 8, 2, 64, 32),  # 物理块大小32
     (2, 128, 8, 1, 128, 16),  # head_dim=128，MQA
     ],
)
def test_paged_decode_attention(num_seqs, seq_len, num_query_heads, num_kv_heads, head_size, block_size):
    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.float16
    x = 8

    num_blocks_per_seq = (seq_len + block_size - 1) // block_size
    total_blocks = num_seqs * num_blocks_per_seq + 4

    key_cache = torch.randn(total_blocks, num_kv_heads, head_size // x, block_size, x, device=device, dtype=dtype)
    value_cache = torch.randn(total_blocks, num_kv_heads, head_size, block_size, device=device, dtype=dtype)

    block_table = torch.zeros(num_seqs, num_blocks_per_seq, device=device, dtype=torch.int32)
    for s in range(num_seqs):
        for b in range(num_blocks_per_seq):
            block_table[s, b] = s * num_blocks_per_seq + b

    query = torch.randn(num_seqs, num_query_heads, head_size, device=device, dtype=dtype)
    seq_lens = torch.full((num_seqs, ), seq_len, device=device, dtype=torch.int32)
    sm_scale = 1.0 / (head_size**0.5)

    output = torch.zeros(num_seqs, num_query_heads, head_size, device=device, dtype=dtype)

    ref_output = reference_paged_decode_attention(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        num_kv_heads,
        sm_scale,
    )

    paged_decode_attention(
        query=query,
        output=output,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
    )

    torch.testing.assert_close(output.float(), ref_output.float(), atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
