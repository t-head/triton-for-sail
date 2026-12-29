# SPDX-License-Identifier: BSD-2-Clause
# Benchmark for _triton_rope's forward branch, isolated from Liger's forward/full modes.
# Upstream benchmark_rope.py times this same operator in forward mode. It reports latency
# but no auditable byte/FLOP formula, so this package emits latency only.
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/triton_rope_triton_liger/bench.py。
# 保留原 BSD SPDX；全文和真实 NOTICE：../licenses/Liger-Kernel-BSD-2-Clause.txt、
# ../licenses/Liger-Kernel-NOTICE.txt；内部新增计时辅助已获公开授权。
# 修改说明：补固定来源、许可和真实测量范围，删除内部辅助/数据库说明，修正静态来源声明。
# 计时完整 rope_apply wrapper，包括 transpose、设置计算、contiguous 检查和单 launch；
# q/k 按 (B,T,H,D) 分配再 transpose，wrapper 再转回后连续化为 no-op，重复旋转同一存储，
# 每个样本不重置 q/k。输入、cos/sin 表生成和 empty_cache 均在计时闭包外。
# 本地表使用 build_cos_sin 默认 base=10000，不调用 Transformers 或上游版本分发；
# 上游 benchmark 使用 liger_rotary_pos_emb/autograd 与自己的 do_bench helper，测量范围不同。
# 保留 B=1、D=128、H_Q=32/H_KV=8、四组 T、六组 warps、bf16 和 requires_grad=True；
# 原文未固定 seed，stages 不扫描、未传 override；BLOCK_SIZE 不是自由 tiling 轴。
# 保留原计时、舍入统计、一次补采、连续切片、JSONL flush 与失败组合跳过；
# 全部失败仍没有显式失败退出，原 timer/退出码不用于独立 CI 成功协议，未执行或验收。
import argparse
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

import torch
import triton

sys.path.insert(0, os.path.dirname(__file__))
from source import build_cos_sin, rope_apply

TARGET_KERNEL = "_triton_rope"
ENTRYPOINT = "rope_apply"
TRIGGER = "local forward wrapper; BACKWARD_PASS=False"
LAUNCHED_KERNELS = [TARGET_KERNEL]
DATA_TYPE = "bf16"

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = ("upstream_bench", ("Liger-Kernel@e44a5fe86d3ee00def43913329e4c4ff70c3b416 "
                                       "benchmark/scripts/benchmark_rope.py setup_rope/token_length speed/forward; "
                                       "benchmark/scripts/benchmark_model_configs.py default Llama-3-8B has "
                                       "hidden_size=4096, q_heads=32, kv_heads=8, bf16, max_position_embeddings=8192. "
                                       "本地固定 T={1024,2048,4096,8192}；上游 sweep 上限由内存 probe 决定，"
                                       "只有成功构造且允许最大长度时才包含全部四项，不声明实际运行结果或相同计时范围。"))


def get_test_configs():
    # 保留固定 MR 的四组 workload；公开配置只证明默认模型参数及 probe 允许的候选长度。
    # H 是原记录的头数键；此模型 H_Q=H=32、H_KV=H//4=8，不引入数据库依赖。
    return [
        {"B": 1, "D": 128, "H": 32, "T": 1024},
        {"B": 1, "D": 128, "H": 32, "T": 2048},
        {"B": 1, "D": 128, "H": 32, "T": 4096},
        {"B": 1, "D": 128, "H": 32, "T": 8192},
    ]


def get_tiling_configs():
    # num_warps 是唯一显式调度轴；不因上游省略参数就声明任何候选版本的默认值已验证。
    # num_stages 未覆盖；BLOCK_SIZE 按 padded head count 计算且 kernel 正文未使用。
    return [
        {"num_warps": 1},
        {"num_warps": 2},
        {"num_warps": 4},
        {"num_warps": 8},
        {"num_warps": 16},
        {"num_warps": 32},
    ]


# 保留已获公开授权的固定 MR 内联计时辅助正文，不引入内部辅助文件依赖。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """Raw per-iteration samples (ms) -> the record's measurement fields (us)."""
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
    """Choose one follow-up `rep` budget from the first measured sample set."""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """Time `fn` and return the measurement fields. Needs CUDA + triton."""
    import torch
    from triton.testing import do_bench  # lazy: only needed on a real device

    def _sample(rep_ms):
        for _ in range(prewarm):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms = do_bench(fn, warmup=warmup, rep=rep_ms, return_mode="all")
        if hasattr(times_ms, "tolist"):  # tensor on some Triton versions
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
        # 保留原低采样标记；不作为独立 CI 的成功证明。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """Contiguous [begin, end) slice; the runner decides the split, not this bench."""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """Append one record as a JSONL line and flush it."""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(tc, til):
    B, D, H, T = tc["B"], tc["D"], tc["H"], tc["T"]
    if H != 32:
        raise ValueError(f"pinned Llama-3-8B workload requires H=32, got {H!r}")
    num_warps = til["num_warps"]

    dtype = torch.bfloat16
    torch.cuda.empty_cache()
    H_Q = H
    q = torch.randn(B, T, H_Q, D, device=DEVICE, dtype=dtype, requires_grad=True).transpose(1, 2)
    H_KV = H // 4
    k = torch.randn(B, T, H_KV, D, device=DEVICE, dtype=dtype, requires_grad=True).transpose(1, 2)
    cos, sin = build_cos_sin(T, D, DEVICE, dtype)

    def run():
        rope_apply(q, k, cos, sin, backward_pass=False, num_warps=num_warps)

    stats = timed_run(run, warmup=25, rep=100)
    return {**stats}


def make_record(test_config, tiling_config, result):
    tier, ref = SHAPE_PROVENANCE
    return {
        "test_config":
        {"params": dict(test_config), "source": "default", "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"params": dict(tiling_config), "source": "default"},
        **{
            k: result[k]
            for k in ("latency_us", "latency_p50_us", "latency_p90_us", "latency_std_us", "n_runs", "warmup_ms", "rep_ms") if k in result
        },
        "data_type": DATA_TYPE,
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


def main():
    parser = argparse.ArgumentParser(description=f"Bench {TARGET_KERNEL}")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--begin", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()

    units = select_work_units(build_work_units(get_test_configs(), get_tiling_configs()), args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    try:
        for tc, til in units:
            try:
                rec = make_record(tc, til, bench(tc, til))
            except Exception as exc:
                print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
                continue
            if _fh is not None:
                emit_record(_fh, rec)
            if not args.json:
                print(f"B={tc['B']:<3} D={tc['D']:<4} H={tc['H']:<3} "
                      f"T={tc['T']:<6} W={til['num_warps']:<3} "
                      f"p50={rec['latency_us']:>10.2f}us "
                      f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")
    finally:
        if _fh is not None:
            _fh.close()


if __name__ == "__main__":
    main()
