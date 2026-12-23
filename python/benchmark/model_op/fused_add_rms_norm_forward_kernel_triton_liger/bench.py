# SPDX-License-Identifier: BSD-2-Clause
# Benchmark for _fused_add_rms_norm_forward_kernel (Liger fused residual-add + RMSNorm
# forward, row-per-program). Metric: latency only — upstream
# benchmark_fused_add_rms_norm.py reports speed(ms)/memory(MB) and gives no bytes/FLOPS
# formula, so no gbps/tflops is derived.
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/fused_add_rms_norm_forward_kernel_triton_liger/bench.py。
# 原 BSD-2-Clause SPDX 保留；全文及真实 NOTICE：
# ../licenses/Liger-Kernel-BSD-2-Clause.txt、../licenses/Liger-Kernel-NOTICE.txt。
# 被调用内核和内联 helper 的 Apache/MIT 适配条款另见 source.py。
# 修改说明：增加来源、许可和真实测量范围，删除内部辅助与数据库说明，修正本地失效行号。
# 计时完整本地 forward wrapper，含 contiguous/view、设置计算、Y/S/RSTD 分配与单 launch；
# 不调用上游 LigerFusedAddRMSNormFunction，不是预分配输出上的纯 kernel 时间。
# X/R 输入分配、empty_cache 在闭包外；bf16、requires_grad=True，原文未固定 seed。
# W 未显式指定 dtype，使用 Torch 默认浮点 dtype，不能声称代码强制 fp32。
# 保留六组 warps、原 do_bench、舍入统计、最多一次补采、连续切片、JSONL 和失败跳过行为。
# 全部组合失败仍无显式失败退出；原 timer/退出码不用于独立 CI 的成功与测量协议。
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
from source import fused_add_rms_norm_forward

TARGET_KERNEL = "_fused_add_rms_norm_forward_kernel"
ENTRYPOINT = "fused_add_rms_norm_forward"
TRIGGER = "default — single launch path, always launches _fused_add_rms_norm_forward_kernel"
LAUNCHED_KERNELS = [TARGET_KERNEL]
DATA_TYPE = "bf16"

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20


DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = (
    "upstream_bench",
    "benchmark/scripts/benchmark_fused_add_rms_norm.py:61-88,91-141; "
    "benchmark/scripts/benchmark_model_configs.py:148-158,236,239-250,525-634; "
    "benchmark/scripts/utils.py:117-173,205-218; "
    "commit e44a5fe86d3ee00def43913329e4c4ff70c3b416; "
    "mode=token_length/default-model=llama_3_8b/forward",
)
SHAPE_PROVENANCE_OVERRIDES = {}


def get_test_configs():
    # 固定公开 benchmark 的默认首项静态推导：前提是内存 probe 和配置构造成功。
    # 对照 benchmark_fused_add_rms_norm.py 与 benchmark_model_configs.py，不表示实际运行结果。
    return [
        {"batch_size": 1024, "hidden_size": 4096},
    ]


def get_tiling_configs():
    # num_warps 为唯一轴；calculate_settings 按 BLOCK_SIZE 阈值选择默认值 4/8/16/32。
    # BLOCK_SIZE=next_power_of_2(hidden_size) 由 workload 决定，不是自由 tiling 轴。
    # num_stages 保持 DEFAULT_NUM_STAGES=2；保留原 1..32 扫描，不宣称已验证 PPU 兼容性。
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
    """Choose one follow-up `rep` budget from the first measured sample set.

    `rep` is a millisecond budget, not a repeat count. When the first sample set is
    short, its slowest observed invocation gives a conservative per-run duration;
    multiplying it by min_runs and 1.2 requests the full minimum in one follow-up
    measurement instead of repeatedly discarding progressively larger samples.
    """
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """Time `fn` and return the measurement fields. Needs CUDA + triton.

    The first sample set is retained when it already reaches min_runs. Otherwise its
    observed invocation time selects one larger `rep` budget and the cell is measured
    exactly once more. No intermediate sample sets are repeatedly generated and discarded.
    """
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
        raise ValueError(
            f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
            f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """Append one record as a JSONL line and flush it."""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(tc, til):
    BT, H = tc["batch_size"], tc["hidden_size"]
    num_warps = til["num_warps"]

    dtype = torch.bfloat16
    torch.cuda.empty_cache()
    # 保留本地原输入行为：X/R 为 bf16 且要求梯度；此 wrapper 不调用 autograd Function。
    # W 没有显式 dtype，使用 Torch 默认浮点类型；通常为 fp32，但代码未强制。
    X = torch.randn(BT, H, device=DEVICE, dtype=dtype, requires_grad=True)
    R = torch.randn(BT, H, device=DEVICE, dtype=dtype, requires_grad=True)
    W = torch.ones(H, device=DEVICE)

    def run():
        fused_add_rms_norm_forward(X, R, W, 1e-6, 0.0, "llama", num_warps=num_warps)

    stats = timed_run(run, warmup=25, rep=100)
    return {**stats}


def make_record(test_config, tiling_config, result):
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(
        tuple(sorted(test_config.items())), SHAPE_PROVENANCE)
    return {
        "test_config": {"params": dict(test_config), "source": "default",
                        "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"params": dict(tiling_config), "source": "default"},
        **{k: result[k] for k in ("latency_us", "latency_p50_us", "latency_p90_us",
                                   "latency_std_us", "n_runs", "warmup_ms", "rep_ms")
           if k in result},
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

    units = select_work_units(
        build_work_units(get_test_configs(), get_tiling_configs()),
        args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl"
             if args.begin is not None else "bench_result.jsonl")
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
                print(f"batch_size={tc['batch_size']:<6} hidden_size={tc['hidden_size']:<5} "
                      f"W={til['num_warps']:<3} p50={rec['latency_us']:>10.2f}us "
                      f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")
    finally:
        if _fh is not None:
            _fh.close()


if __name__ == "__main__":
    main()
