# SPDX-License-Identifier: Apache-2.0
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/fused_moe_kernel_triton_vllm/test.py
# 保留原 Apache SPDX；完整许可见 ../licenses/Apache-2.0.txt，不将本文件改标 MIT。
# 内部新增独立 Torch 参考和测试已获公开授权；新增部分另适用仓库根 ../../../../LICENSE。
# 所调用 source 的 vLLM 版权与固定公开对照另见 source.py。
# 修改通知：增加固定来源、许可及参考范围，中文化注释；保留执行正文、五项及原容差。
# 参考是 fp16 matmul 结果及可选 fp16 路由乘法，比较前转 FP32 不代表 FP32 数学参考。
# 测试调用完整本地单 GEMM wrapper（含 alignment/分配），不是 bench 的直接 launch。
# 不覆盖量化、bias、naive assignment、缺 rank 专家、非法路由/调度或 benchmark 大 shape。
# 本例未执行测试或构建，未验收为 CI 实例；不追加 skip、xfail、rerun 或放宽容差。
"""对照内部自写逐 token/top-k slot Torch 参考，输出不沿 top-k 求和。"""

import torch
import pytest

# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from source import fused_moe

TARGET_KERNEL = "fused_moe_kernel"


def fused_moe_reference(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mul_routed_weight: bool = True,
) -> torch.Tensor:
    """逐 slot 选专家矩阵，x @ W.T 后可选乘路由权重。

    返回 [num_tokens*top_k,N]；参考保留输入低精度，而非独立 FP32 累加参考。
    """
    num_tokens, K = hidden_states.shape
    E, N, _ = expert_weights.shape
    top_k = topk_ids.shape[1]

    output = torch.zeros(
        (num_tokens * top_k, N),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    for token_idx in range(num_tokens):
        for k in range(top_k):
            expert_id = topk_ids[token_idx, k].item()
            # W 存为 [N,K]；kernel 通过 stride 按 [K,N] tile 读取。
            W = expert_weights[expert_id]
            x = hidden_states[token_idx]
            result = x @ W.T

            if mul_routed_weight:
                result = result * topk_weights[token_idx, k]

            out_idx = token_idx * top_k + k
            output[out_idx] = result

    return output


@pytest.mark.parametrize("num_tokens,hidden_dim,intermediate_dim,num_experts,top_k", [
    (32, 128, 256, 4, 2),
    (64, 256, 512, 8, 2),
    (128, 512, 1024, 8, 2),
    (16, 128, 256, 4, 1),
])
def test_fused_moe_correctness(num_tokens, hidden_dim, intermediate_dim, num_experts, top_k):
    """保留四项加权参考比较、默认 wrapper 配置与原1e-2容差。"""
    torch.manual_seed(42)
    device = "cuda"

    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float16, device=device)
    expert_weights = torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float16, device=device) * 0.01

    # 随机归一化权重；randint 的默认整数 ID 可含重复专家，不是 bench 的 topk 构造。
    topk_weights = torch.rand(num_tokens, top_k, dtype=torch.float16, device=device)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), device=device)

    triton_output = fused_moe(
        hidden_states,
        expert_weights,
        topk_weights,
        topk_ids,
        mul_routed_weight=True,
    )

    ref_output = fused_moe_reference(
        hidden_states,
        expert_weights,
        topk_weights,
        topk_ids,
        mul_routed_weight=True,
    )

    # 这里只转换比较 dtype，不改变参考 matmul 和路由乘法精度。
    triton_f32 = triton_output.float()
    ref_f32 = ref_output.float()

    torch.testing.assert_close(triton_f32, ref_f32, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens,hidden_dim,intermediate_dim,num_experts,top_k", [
    (64, 256, 512, 8, 2),
])
def test_fused_moe_no_routing_weight(num_tokens, hidden_dim, intermediate_dim, num_experts, top_k):
    """保留一项不乘路由权重的测试、seed=123 和原容差。"""
    torch.manual_seed(123)
    device = "cuda"

    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.float16, device=device)
    expert_weights = torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float16, device=device) * 0.01

    topk_weights = torch.ones(num_tokens, top_k, dtype=torch.float16, device=device)
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), device=device)

    triton_output = fused_moe(
        hidden_states,
        expert_weights,
        topk_weights,
        topk_ids,
        mul_routed_weight=False,
    )

    ref_output = fused_moe_reference(
        hidden_states,
        expert_weights,
        topk_weights,
        topk_ids,
        mul_routed_weight=False,
    )

    triton_f32 = triton_output.float()
    ref_f32 = ref_output.float()

    torch.testing.assert_close(triton_f32, ref_f32, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
