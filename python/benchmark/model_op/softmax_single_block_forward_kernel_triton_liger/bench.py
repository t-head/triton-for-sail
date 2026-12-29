# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/softmax_single_block_forward_kernel_triton_liger/bench.py。
# 修改说明：增加来源、版权、许可及测量范围；删除内部辅助与数据库说明，修正 wrapper/provenance 说明，保留执行行为。
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# 保留原 SPDX；BSD 全文：../licenses/Liger-Kernel-BSD-2-Clause.txt；真实 NOTICE：../licenses/Liger-Kernel-NOTICE.txt。
# 所调用 source 的内联 Unsloth helper 另适用 Apache-2.0，见 ../licenses/Unsloth-Apache-2.0.txt。
# 未验收为独立 CI 实例；原 do_bench、舍入统计、补采和失败组合跳过不是独立 CI 协议。
# 计时包含完整本地 forward wrapper：contiguous/view、设置计算、输出分配和单内核 launch；输入生成与 empty_cache 在闭包外。
# requires_grad=True 仅是输入属性，本地 wrapper 不调用上游 LigerSoftmax autograd Function。
# SPDX-License-Identifier: BSD-2-Clause
# Benchmark for _softmax_single_block_forward_kernel (Liger softmax forward, whole row in
# one column tile, one program per row).
# Workload reproduces the pinned upstream benchmark_softmax.py source-guaranteed first
# token-length cell: BT=1024 rows, Llama-3-8B hidden_size=4096, bf16, mode="forward".
# Metric: latency only — upstream reports speed(ms)/memory(MB) and gives no bytes/FLOPS
# formula, so no gbps/tflops is derived.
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
from source import softmax_single_block_forward

TARGET_KERNEL = "_softmax_single_block_forward_kernel"
ENTRYPOINT = "softmax_single_block_forward"
TRIGGER = "n_cols <= BLOCK_SIZE = next_power_of_2(n_cols) — upstream's default softmax path"
LAUNCHED_KERNELS = [TARGET_KERNEL]
DATA_TYPE = "bf16"

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = ("upstream_bench",
                    ("upstream_bench: benchmark/scripts/benchmark_softmax.py:24-46,63-85 + "
                     "benchmark/scripts/benchmark_model_configs.py:148-158,239-250,525-634 + "
                     "benchmark/scripts/utils.py:117-173,205-218,471-510 at commit "
                     "e44a5fe86d3ee00def43913329e4c4ff70c3b416; mode=forward, default "
                     "sweep_mode=token_length and default model=llama_3_8b. The exact "
                     "source-guaranteed cell is BT=1024 x hidden_size=4096, dtype=torch.bfloat16; "
                     "larger BT values depend on the adaptive memory probe and are excluded. "
                     "setup_softmax creates x[BT,hidden_size] with requires_grad=True; this extraction "
                     "times its local forward wrapper on fixed x, not the upstream autograd Function."))
SHAPE_PROVENANCE_OVERRIDES = {}


def get_test_configs():
    # benchmark_model_configs.py:525-634 unconditionally starts the pinned default
    # token-length sweep at BT=1024; subsequent powers of two depend on its adaptive
    # memory probe and therefore are not source-guaranteed workload cells.
    # Softmax's canonical keys are M=BT (flattened batch*sequence rows) and
    # N=H (the last-dimension hidden size); the relationship is exact, not inferred.
    return [
        {"M": 1024, "N": 4096},
    ]


def get_tiling_configs():
    # TILING AXES (B13) -- one axis per line:
    #   num_warps -- scheduling-only tuning. For H=4096, pinned calculate_settings at
    #   src/liger_kernel/ops/utils.py:45-62 selects upstream baseline num_warps=8.
    #   Other values remain tuning configs; BLOCK_SIZE=4096 is derived from H and is
    #   never tuned here.
    return [
        {"num_warps": 4},
        {"num_warps": 8},
        {"num_warps": 16},
    ]


# 原来源计时与切片辅助正文内联保留，不用于独立 CI 的固定 Torch Event 协议。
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
        # 原来源低采样标记，不由独立 CI 消费。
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
    BT, H = tc["M"], tc["N"]
    num_warps = til["num_warps"]

    dtype = torch.bfloat16
    torch.cuda.empty_cache()
    # Matches setup_softmax: one fixed bf16 leaf input with requires_grad=True.
    x = torch.randn(BT, H, device=DEVICE, dtype=dtype, requires_grad=True)

    def run():
        # 本地 forward wrapper 含输出分配、设置计算与 launch，不调用上游 autograd Function。
        softmax_single_block_forward(x, num_warps=num_warps)

    stats = timed_run(run, warmup=25, rep=100)
    return {**stats}


def make_record(test_config, tiling_config, result):
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tuple(sorted(test_config.items())), SHAPE_PROVENANCE)
    tiling_source = "default" if tiling_config["num_warps"] == 8 else "auto_tuning"
    return {
        "test_config":
        {"params": dict(test_config), "source": "default", "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"params": dict(tiling_config), "source": tiling_source},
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
                print(f"BT={tc['M']:<6} H={tc['N']:<6} W={til['num_warps']:<3} "
                      f"p50={rec['latency_us']:>10.2f}us "
                      f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")
    finally:
        if _fh is not None:
            _fh.close()


if __name__ == "__main__":
    main()
