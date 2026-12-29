# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/fused_moe_kernel_triton_vllm/source.py
# 原来源：vllm-project/vllm，main，原 header 短 commit 51a99565c3。
# 固定公开对照：51a99565c398c8320de8131e07731c75c52eb87c
# vllm/model_executor/layers/fused_moe/fused_moe.py；完整许可见 ../licenses/Apache-2.0.txt。
# 已获公开授权的内部新增 Torch alignment/wrapper 另适用仓库根 ../../../../LICENSE。
# 修改通知：增加固定来源、许可及范围说明，中文化计算说明；保留固定 MR 执行正文。
# MR 不含公开 kernel 的 SWAP_AB 参数/分支；不声称整文件字节一致或完整公开 dispatch 原样。
# 保留单 expert-GEMM kernel、内联写零 helper 与本地 alignment/wrapper；不含 GPTQ/AWQ、
# SGLang 配置 helper、router 选择、两层 GEMM/activation/top-k sum、expert-parallel 通信或模型推理。
# wrapper 固定非量化、无 bias、非 naive assignment、SPLIT_K=1，返回 [tokens*top_k,N]，不沿 top_k 求和。
# kernel 中 SPLIT_K 未用于拆分归约；保留量化/bias/缺本 rank expert 写零分支，但本地 wrapper 不启用。
# alignment 按专家逐次 sum().item()/nonzero 和 padded count.item()，有设备操作及 host 同步，
# 不使用上游 custom op、expert_map/invalid-expert 配置；非法路由与非法调度不增加安全保证。
# 原设备元数据为 NVIDIA Blackwell 数据中心卡，不构成设备兼容或 CI 验收；本例未执行测试或构建。

"""单次路由 expert GEMM 的固定 Triton 提取及最小本地 wrapper。"""

import torch
import triton
import triton.language as tl


@triton.jit
def write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    compute_type,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel(
    # 输入、专家矩阵、输出及可选 bias/scale 指针。
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    # 各轴元素步长；专家矩阵按 [E,N,K] 存储、按 [K,N] tile 访问。
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bbe,
    stride_bbn,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """按专家排序的 token tile 与对应专家权重相乘。

    A 为 [tokens,K]，B 为 [E,N,K]。sorted_token_ids 保存展平的
    token/top-k slot，padding 使用 num_valid_tokens 作为无效 ID；
    expert_ids 每个 M tile 指定一个专家。输出按原 slot 写回；
    本地 wrapper 的 C 为 [tokens*top_k,N]，没有 top-k 合并。
    """
    # grouped program 顺序促进同组权重的 L2 复用。
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    if not naive_block_assignment:
        offs_token_id = pid_m * BLOCK_SIZE_M + offs
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(
            offs == 0,
            pid_m,
            num_valid_tokens,
        )
    # 大 token 数下避免 stride*offset 的 int32 溢出。
    offs_token = offs_token.to(tl.int64)

    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # 当前 expert-parallel rank 不含该专家时写零；本地 alignment 不生成 -1。
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    if use_int8_w8a16:
        b_scale_ptrs = (
            b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
        )
        b_scale = tl.load(b_scale_ptrs)

    if use_fp8_w8a8 or use_int8_w8a8:
        if group_k > 0 and group_n > 0:
            a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
            offs_bsn = offs_bn // group_n
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn
            )
        elif per_channel_quant:
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
            )
            b_scale = tl.load(b_scale_ptrs)
            a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
            a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
        else:
            a_scale = tl.load(a_scale_ptr)
            b_scale = tl.load(b_scale_ptr + off_experts)
    if HAS_BIAS:
        bias_ptrs = b_bias_ptr + off_experts * stride_bbe + offs_bn * stride_bbn
        bias = tl.load(bias_ptrs, mask=(offs_bn < N), other=0.0)

    # FP32 累加，沿 K 推进指针；只在末尾转换输出类型。
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        if use_int8_w8a16:
            accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
        elif use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                k_start = k * BLOCK_SIZE_K
                offs_ks = k_start // group_k
                a_scale = tl.load(
                    a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                )
                b_scale = tl.load(b_scale_ptrs + offs_ks * stride_bsk)

                accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
            else:
                if use_fp8_w8a8:
                    accumulator = tl.dot(a, b, acc=accumulator)
                else:
                    accumulator += tl.dot(a, b)
        else:
            accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if use_int8_w8a16:
        accumulator = accumulator * b_scale
    elif (use_fp8_w8a8 or use_int8_w8a8) and not (group_k > 0 and group_n > 0):
        accumulator = accumulator * a_scale * b_scale

    # 先反量化，再加 bias；bias 不乘量化 scale。
    if HAS_BIAS:
        accumulator += bias[None, :]

    # 路由权重在 FP32 累加器上乘，之后只做一次输出类型转换。
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(
            topk_weights_ptr + offs_token,
            mask=token_mask,
            other=0,
        )
        accumulator *= moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """本地 Torch alignment，不调用 vLLM C++ custom op。

    按专家统计并补到 block_size 倍数，保留展平 slot 索引；
    返回 sorted_token_ids、expert_ids、num_tokens_post_padded。
    """
    flatten_ids = topk_ids.view(-1)
    num_tokens_total = flatten_ids.numel()

    tokens_per_expert = torch.zeros(
        num_experts, dtype=torch.int32, device=topk_ids.device
    )
    for i in range(num_experts):
        tokens_per_expert[i] = (flatten_ids == i).sum().item()

    padded_per_expert = ((tokens_per_expert + block_size - 1) // block_size) * block_size

    total_padded = padded_per_expert.sum().item()
    num_tokens_post_padded = torch.tensor([total_padded], dtype=torch.int32, device=topk_ids.device)

    sorted_token_ids = torch.full(
        (total_padded,), num_tokens_total, dtype=torch.int32, device=topk_ids.device
    )
    expert_ids_out = torch.empty(
        (total_padded // block_size,), dtype=torch.int32, device=topk_ids.device
    )

    offset = 0
    for expert_idx in range(num_experts):
        count = padded_per_expert[expert_idx].item()
        num_blocks = count // block_size
        expert_ids_out[offset // block_size : offset // block_size + num_blocks] = expert_idx
        token_indices = (flatten_ids == expert_idx).nonzero(as_tuple=True)[0].to(torch.int32)
        actual_count = token_indices.numel()
        sorted_token_ids[offset : offset + actual_count] = token_indices
        # 剩余 padding 保持无效 ID，内核用 token_mask 屏蔽。
        offset += count

    return sorted_token_ids, expert_ids_out, num_tokens_post_padded


def fused_moe(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mul_routed_weight: bool = True,
    BLOCK_SIZE_M: int = 64,
    BLOCK_SIZE_N: int = 64,
    BLOCK_SIZE_K: int = 32,
    GROUP_SIZE_M: int = 8,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    """单个 expert GEMM，返回 [num_tokens*top_k,N] 的各路由 slot 输出。

    输入分别为 [tokens,K]、[E,N,K]、[tokens,top_k] 权重和专家 ID。
    专家选择由调用者提供；这里只整理路由，可选乘权重，不沿 top_k 合并。
    """
    num_tokens, K = hidden_states.shape
    E, N, _ = expert_weights.shape
    top_k = topk_ids.shape[1]

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, BLOCK_SIZE_M, E
    )

    num_valid_tokens = num_tokens * top_k
    C = torch.zeros(
        (num_valid_tokens, N),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    topk_weights_flat = topk_weights.view(-1).contiguous()

    EM = sorted_token_ids.size(0)

    if hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    else:
        compute_type = tl.float32

    grid = (
        triton.cdiv(EM, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),
    )

    # 非量化、无 bias 路径中不访问这些空指针。
    dummy = torch.empty(0, device=hidden_states.device)

    fused_moe_kernel[grid](
        hidden_states,
        expert_weights,
        C,
        dummy,
        dummy,
        dummy,
        topk_weights_flat,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        num_valid_tokens,
        hidden_states.stride(0),
        hidden_states.stride(1),
        expert_weights.stride(0),
        expert_weights.stride(2),
        expert_weights.stride(1),
        C.stride(0),
        C.stride(1),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        per_channel_quant=False,
        naive_block_assignment=False,
        HAS_BIAS=False,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        SPLIT_K=1,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return C
