# SPDX-License-Identifier: BSD-2-Clause
# Benchmark for _layer_norm_backward_kernel (Liger LayerNorm backward).
# Metric: latency only — upstream benchmark_layer_norm.py reports speed(ms)/memory(MB) and
# gives no bytes/FLOPS formula, so no gbps/tflops is derived.
# Copyright 2024 LinkedIn Corporation. All Rights Reserved.
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，
# tests/model_op/layer_norm_backward_kernel_triton_liger/bench.py。
# 保留原 BSD SPDX；完整许可证和真实 NOTICE 见 ../licenses/Liger-Kernel-BSD-2-Clause.txt、
# ../licenses/Liger-Kernel-NOTICE.txt；内部新增计时辅助已获公开授权。
# 被调用设置 helper 的 Apache 归属和本地统计 helper 的根 MIT 另见 source.py。
# 修改说明：补来源、归属、许可与测量范围，删除内部辅助/数据库说明，修正首项和同值声明。
# Mean/RSTD 只在 setup 用 Torch 准备一次，统计重算不在闭包内；不保证与公开 forward 逐位相同。
# 实际计时完整 backward wrapper：contiguous/view、设备属性查询、_DW/_DB/DX 分配、
# 设置计算、一个 Triton launch，以及 Torch DW/DB 归约和 dtype 转换；不是纯 kernel 时间。
# 输入、统计和 dY 生成在闭包外；bf16、requires_grad=True、未固定 seed、eps=1e-6 保持不变。
# 保留一个 workload、四组 warps、未覆盖 stages、原 do_bench、舍入统计、一次补采、连续切片、
# JSONL flush 和组合失败跳过；全部失败仍无显式失败退出，原 timer/退出码不用于独立 CI。
# 上游 backward timer 使用 autograd/grad_to_none/retain_graph，本地直接调用 wrapper，范围不同。
# G="NA" 只保留原记录占位参数而非待补 source；未执行测试、构建或设备/CI 验收。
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
from source import compute_mean_rstd, layer_norm_backward

TARGET_KERNEL = "_layer_norm_backward_kernel"
ENTRYPOINT = "layer_norm_backward"
TRIGGER = "local backward wrapper; one Triton launch plus Torch gradient reductions"
LAUNCHED_KERNELS = [TARGET_KERNEL]
DATA_TYPE = "bf16"

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = (
    "upstream_bench",
    "Liger-Kernel@e44a5fe86d3ee00def43913329e4c4ff70c3b416; "
    "benchmark/scripts/benchmark_layer_norm.py setup/token_length speed/backward; "
    "benchmark/scripts/benchmark_model_configs.py default llama_3_8b D=4096,bf16. "
    "本地固定 (T,D)=(1024,4096)、G=NA；公开首项以 probe/配置构造成功为前提，"
    "这是静态配置推导，不是实际运行结果。公开 utils.py 在计时前创建 y 和 randn_like(y)，"
    "计时 autograd backward(retain_graph=True)，本地预备统计后计时完整 backward wrapper，"
    "包含分配及 Torch DW/DB 归约，不声明同值统计或相同计时范围。",
)


def get_test_configs():
    # 保留固定 MR 首项；公开默认模型证明 D=4096，T=1024 推导以 probe/配置成功为前提。
    # 不增加依赖实际 sweep 状态的其他 workload，也不声称已获得设备观测。
    return [
        {"D": 4096, "G": "NA", "T": 1024},
    ]


def get_tiling_configs():
    # D=4096 对照 calculate_settings 默认 warps=8；其余值保留为原显式调度覆盖。
    # stages 未传 override，不据上游默认值声明任何候选版本已验证。
    return [
        {"num_warps": 8},
        {"num_warps": 4},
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
    """Choose one follow-up rep budget from the first sample set."""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """Time fn, with at most one follow-up sample pass."""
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
        # 保留原低采样标记，不用于独立 CI 成功判断。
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
    D, T = tc["D"], tc["T"]
    num_warps = til["num_warps"]

    dtype = torch.bfloat16
    X = torch.randn(T, D, device=DEVICE, dtype=dtype, requires_grad=True)
    W = torch.ones(D, device=DEVICE, dtype=dtype, requires_grad=True)
    B = torch.zeros(D, device=DEVICE, dtype=dtype, requires_grad=True)
    # 上游预先创建 y 和 dY；本地仅用 Torch 准备统计，不调用公开 forward/autograd。
    # 保留相同统计存储 dtype 策略，不保证不同归约实现产生逐位相同的 Mean/RSTD。
    Mean, RSTD = compute_mean_rstd(X, 1e-6)
    dY = torch.randn_like(X)

    def run():
        return layer_norm_backward(dY, X, W, B, Mean, RSTD, 1e-6, num_warps=num_warps)

    return timed_run(run, warmup=25, rep=100)


def make_record(test_config, tiling_config, result):
    tier, ref = SHAPE_PROVENANCE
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
                print(f"T={tc['T']:<6} D={tc['D']:<5} W={til['num_warps']:<3} "
                      f"p50={rec['latency_us']:>10.2f}us "
                      f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")
    finally:
        if _fh is not None:
            _fh.close()


if __name__ == "__main__":
    main()
