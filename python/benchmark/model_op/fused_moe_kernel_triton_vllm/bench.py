# SPDX-License-Identifier: Apache-2.0
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/fused_moe_kernel_triton_vllm/bench.py
# 保留原 Apache SPDX；所调用 source 的 vLLM 版权与许可见 source.py、../licenses/Apache-2.0.txt。
# 已获公开授权的内部新增适配/计时辅助另适用仓库根 ../../../../LICENSE。
# 修改通知：补固定来源和许可；删除内部辅助路径、历史产物和未核验配置来源说明，中文化注释。
# 保留固定 MR 的 shape/tiling 筛选、输入、launch、原 do_bench、统计、切片及失败行为。
# 本例未执行测试或构建，未验收为 CI 实例；原 timer/退出码不用于独立 CI 成功协议。
"""计时一个路由 expert GEMM 的直接 kernel launch，不是完整 MoE 层。

输入、路由、Torch alignment、输出分配、权重展平、dummy 和 grid 在闭包外。
alignment 包含设备操作及 host 同步，不是纯 host 排序。闭包内仍求值 stride 等参数；
重复调用覆盖同一输出且不读取原输出。没有 router、第二 GEMM、activation 或 top-k sum。
公开 shape 表只作为参数参考，全部本地输入为 fp16，不复现 FP8/FP4 模型或端到端推理。
"""
import argparse
import json
import os
import math
import statistics
import sys
from datetime import datetime, timezone

import torch
import triton
import triton.language as tl

sys.path.insert(0, __import__("os").path.dirname(__file__))
from source import fused_moe_kernel, moe_align_block_size  # noqa: E402

TARGET_KERNEL = "fused_moe_kernel"
ENTRYPOINT = "fused_moe_kernel"
TRIGGER = "固定非量化、无 bias 的单 expert GEMM 直接 launch；输入路由已准备，不含完整 MoE 层或 wrapper"
LAUNCHED_KERNELS = ["fused_moe_kernel"]

# 保留原分片提示，不公开历史时长或承诺运行预算。
BENCH_SHARD_SIZE = 37
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
DATA_TYPE = DTYPE_NAME[DTYPE]

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 固定公开对照：vllm-project/vllm @ 51a99565c398c8320de8131e07731c75c52eb87c。
# 相关 shape 表与 batch_sizes 包含下列参数；不声称完整公开 benchmark 或 tuned 配置已复现。
# 保留原三项排除，54 候选减为51 workload；不公开历史排除分析或测量结果。
SHAPE_PROVENANCE = ("upstream_bench", "固定 vLLM 51a99565c398c8320de8131e07731c75c52eb87c 的 shape/token 参数参考；"
                    "保留原三项排除和 fp16 单矩阵测量，不表示完整 MoE 或量化模型复现")

# 元组顺序为 E、topk、hidden、intermediate；本地直接将表值用作单矩阵 N。
# FP8/FP4 表中的 intermediate 在公开首层构造中另乘2，不把本地单 N 泛称完整 gate-up。
# get_test_configs 仍从这些 key 导出 workload；只调整公开说明，不改变数值或筛选。
SHAPE_PROVENANCE_OVERRIDES = {
    "T{}_H{}_I{}_E{}_k{}".format(t, h, i, e, tk):
    ("upstream_bench", "dims = {} {} [E={},topk={},hidden={},inter={}] @ vllm "
     "51a99565c398c8320de8131e07731c75c52eb87c {}; num_tokens={} "
     "from batch_sizes @ benchmarks/kernels/benchmark_moe.py; "
     "本地 fp16 单 GEMM，shape 标签不表示量化或完整模型复现".format(m, g, e, tk, h, i, r, t))
    for (m, g, e, tk, h, i, r) in [
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", "w1 fused gate-up shape", 8, 2, 4096, 28672,
         "benchmarks/kernels/benchmark_shapes.py"),
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", "w2 down-projection shape", 8, 2, 14336, 4096,
         "benchmarks/kernels/benchmark_shapes.py"),
        ("deepseek-ai/DeepSeek-V2-Lite", "expert matrix shape", 64, 6, 2048, 1408,
         "benchmarks/kernels/benchmark_shapes.py"),
        ("ibm-granite/granite-3.0-1b-a400m", "expert matrix shape", 32, 8, 1024, 1024,
         "benchmarks/kernels/benchmark_shapes.py"),
        ("mixtral-8x7b", "table intermediate as single N", 8, 2, 4096, 14336,
         "benchmarks/kernels/benchmark_cutlass_moe_fp8.py"),
        ("deepseek-v2", "table intermediate as single N", 160, 6, 5120, 12288,
         "benchmarks/kernels/benchmark_cutlass_moe_fp8.py"),
        ("glm45-fp8", "table intermediate as single N", 128, 8, 4096, 1408,
         "benchmarks/kernels/benchmark_cutlass_moe_fp8.py"),
        ("Llama-4-Maverick-17B-128E-Instruct-FP8", "table intermediate as single N", 128, 1, 5120, 8192,
         "benchmarks/kernels/benchmark_cutlass_moe_fp8.py"),
        ("nvidia/DeepSeek-R1-FP4", "table intermediate as single N", 256, 8, 2048, 7168,
         "benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py"),
    ]
    for t in (1, 16, 64, 256, 1024, 4096)
    if (t, e, tk, h, i) not in ((1, 32, 8, 1024, 1024), (1, 64, 6, 2048, 1408), (1, 128, 1, 5120, 8192))
}


def get_test_configs():
    """只返回 problem size：九组参数×六个 token 数，保留三项排除。"""
    out = []
    for name in SHAPE_PROVENANCE_OVERRIDES:
        t, h, i, e, k = (int(part[1:]) for part in name.split("_"))
        out.append({"num_tokens": t, "hidden_dim": h, "intermediate_dim": i, "num_experts": e, "top_k": k})
    return out


def get_tiling_configs():
    """保留固定 MR 调度轴和筛选，不宣称来自全部公开 tuned 文件。"""
    # 228KiB 是原静态估算限制，不是目标设备配置合法性的证明。
    # SPLIT_K 固定1且 kernel 未拆分 K；num_ctas 未传入。
    smem_limit = 228 * 1024
    return [{
        "BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "num_warps": w, "num_stages": s
    }
            for bm in (16, 32, 64, 128)
            for bn in (32, 64, 128, 256)
            for bk in (64, 128, 256)
            for gm in (1, 16)
            for w in (4, 8)
            for s in (3, )
            if not (bn == 256 and bk == 256) if (bm * bk + bk * bn) * DTYPE.itemsize * s <= smem_limit]


# 保留固定 MR 内联计时正文；它不是独立 CI 的固定 Torch Event 协议。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    us = sorted(t * 1000.0 for t in all_ms)
    p50 = statistics.median(us)
    if len(us) > 1:
        p90 = statistics.quantiles(us, n=10, method="inclusive")[8]
        std = statistics.stdev(us)
    else:
        p90, std = us[0], 0.0
    return {
        "latency_us": round(p50, 2),
        "latency_p50_us": round(p50, 2),
        "latency_p90_us": round(p90, 2),
        "latency_std_us": round(std, 2),
        "n_runs": len(us),
        "warmup_ms": warmup_ms,
        "rep_ms": rep_ms,
    }


def rep_for_min_runs(rep_used, times_ms, min_runs=MIN_RUNS):
    """首批不足时根据样本数量及最慢样本选择一次补采预算，rep 单位为毫秒。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留首批足量样本，否则只补采一次；MAX_REP_PASSES 不是四次循环。"""
    import torch
    from triton.testing import do_bench

    def _sample(rep_ms):
        for _ in range(prewarm):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms = do_bench(fn, warmup=warmup, rep=rep_ms, return_mode="all")
        if hasattr(times_ms, "tolist"):
            times_ms = times_ms.tolist()
        if not times_ms:
            raise RuntimeError("do_bench returned no samples")
        return times_ms

    rep_used = rep
    times_ms = _sample(rep_used)
    need = rep_for_min_runs(rep_used, times_ms, min_runs)
    if need > rep_used:
        rep_used = need
        times_ms = _sample(rep_used)

    stats = _timing_stats(times_ms, warmup, rep_used)
    if stats["n_runs"] < min_runs:
        # 原局部标记不在 make_record 的字段列表中输出。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """保留连续 [begin,end) 切片，不改变 workload 或拆分策略。"""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """逐行 JSONL 写入并 flush；没有改变原关闭及异常处理行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config, tiling_config):
    """先准备张量和 alignment，再计时一次直接 kernel launch。

    路由和输出等准备在闭包外；本地 alignment 有设备操作及 host 同步。
    闭包复用同一固定路由和输出，不测 wrapper、分配或完整 MoE 层。
    """
    torch.manual_seed(0)
    num_tokens = test_config["num_tokens"]
    K = test_config["hidden_dim"]
    N = test_config["intermediate_dim"]
    E = test_config["num_experts"]
    top_k = test_config["top_k"]

    bm = tiling_config["BLOCK_SIZE_M"]
    bn = tiling_config["BLOCK_SIZE_N"]
    bk = tiling_config["BLOCK_SIZE_K"]
    gm = tiling_config["GROUP_SIZE_M"]
    num_warps = tiling_config["num_warps"]
    num_stages = tiling_config["num_stages"]

    hidden_states = torch.randn(num_tokens, K, dtype=DTYPE, device=DEVICE)
    # 保留原0.01幅度控制；随机输入不构成无溢出保证。
    expert_weights = torch.randn(E, N, K, dtype=DTYPE, device=DEVICE) * 0.01
    # 本地 Torch logits -> softmax -> topk -> 归一化，不调用上游 fused_topk。
    gating_output = torch.randn(num_tokens, E, dtype=torch.float32, device=DEVICE)
    routing = torch.softmax(gating_output, dim=-1)
    topk_weights, topk_ids = torch.topk(routing, top_k, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(DTYPE)
    topk_ids = topk_ids.to(torch.int32)

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(topk_ids, bm, E)
    num_valid_tokens = num_tokens * top_k
    C = torch.zeros((num_valid_tokens, N), dtype=DTYPE, device=DEVICE)
    topk_weights_flat = topk_weights.view(-1).contiguous()
    dummy = torch.empty(0, device=DEVICE)

    EM = sorted_token_ids.size(0)
    compute_type = tl.float16 if DTYPE == torch.float16 else tl.bfloat16
    grid = (triton.cdiv(EM, bm) * triton.cdiv(N, bn), )

    def run():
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
            MUL_ROUTED_WEIGHT=True,
            top_k=top_k,
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            per_channel_quant=False,
            naive_block_assignment=False,
            HAS_BIAS=False,
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=gm,
            SPLIT_K=1,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return timed_run(run)


def make_record(test_config, tiling_config, result):
    """保留固定 MR 记录字段，公开来源说明不包含历史测量产物。"""
    tc_name = "T{num_tokens}_H{hidden_dim}_I{intermediate_dim}_E{num_experts}_k{top_k}".format(**test_config)
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    return {
        "test_config":
        {"name": tc_name, "params": test_config, "source": "default", "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {
            "name":
            "M{BLOCK_SIZE_M}_N{BLOCK_SIZE_N}_K{BLOCK_SIZE_K}_G{GROUP_SIZE_M}_w{num_warps}_s{num_stages}".format(
                **tiling_config), "params":
            tiling_config, "source":
            "default"
        },
        **{
            k: result[k]
            for k in ("latency_us", "latency_p50_us", "latency_p90_us", "latency_std_us", "n_runs", "warmup_ms", "rep_ms", "tflops", "gbps") if k in result
        },
        "data_type": DTYPE_NAME[DTYPE],
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    units = select_work_units(build_work_units(get_test_configs(), get_tiling_configs()), args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        try:
            rec = make_record(tc, til, bench(tc, til))
        except Exception as exc:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
            continue
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{rec['test_config']['name']:<28} "
                  f"{rec['tiling_config']['name']:<28} {rec['latency_us']:>10.2f}us")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
