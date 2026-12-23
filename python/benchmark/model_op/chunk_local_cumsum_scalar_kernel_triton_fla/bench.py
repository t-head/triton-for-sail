# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/chunk_local_cumsum_scalar_kernel_triton_fla/bench.py。
# 修改说明：增加来源与许可路径，删除内部辅助引用和数据库消费说明，修正 wrapper 测量范围；保留执行行为。
# 本 benchmark 为已获公开授权的内部新增代码，适用仓库根 MIT LICENSE。
# 所调用 FLA 内核的 MIT 全文见 ../licenses/flash-linear-attention-MIT.txt；未验收为独立 CI 实例。
"""Bench for chunk_local_cumsum_scalar_kernel (FLA chunk-local prefix sum).

原来源计时与切片辅助正文内联保留；不用于独立 CI 的固定 Torch Event 协议。
计时闭包调用完整 chunk_local_cumsum_scalar wrapper，包含输出分配、参数准备与单内核 launch，
不是预分配输出上的纯 kernel 时间。输入分配位于闭包外。
原 do_bench 使用 warmup=25、rep=100、return_mode="all"；记录 p50/p90/std/n_runs，latency_us 为 p50。
原样保留最多一次增大 rep 的补采及失败组合跳过行为，不将其作为独立 CI 成功协议。
内核读取 g 并写出 fp32 平面；此原 benchmark 没有计算 TFLOPS 或 bytes 指标。
"""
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
from source import chunk_local_cumsum_scalar

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "chunk_local_cumsum_scalar_kernel"
ENTRYPOINT = "chunk_local_cumsum_scalar"
TRIGGER = "direct launch via chunk_local_cumsum_scalar; the production path REVERSE=False, HAS_SCALE=False, IS_VARLEN=False, HEAD_FIRST=False"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
DTYPE = torch.float32   # g is fp32 in every FLA caller; the output is fp32 as well
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

MIN_RUNS = 20           # 原 benchmark 的采样目标，不是独立 CI 协议
MAX_REP_PASSES = 4      # 保留原常量；当前正文仅做一次补采

# --- shape provenance (B27/B27.1) ------------------------------------------------
# Tier upstream_bench: (B, T, H) are upstream's own benchmark shape table,
# benchmarks/ops/registry.py:194-201 (SHAPE_CONFIGS), all six entries; D is dropped
# because a scalar cumsum has no head-dim. BT=64 is the chunk length every FLA caller
# passes (fla/ops/gated_delta_rule/chunk.py:48) and is a workload key, not a tiling axis.
SHAPE_PROVENANCE = ("upstream_bench",
                    "benchmarks/ops/registry.py:194-201 SHAPE_CONFIGS (B,T,H), all six "
                    "entries; BT=64 per fla/ops/gated_delta_rule/chunk.py:48")
SHAPE_PROVENANCE_OVERRIDES = {}


# Shapes: upstream's SHAPE_CONFIGS at benchmarks/ops/registry.py:194-201.
def get_test_configs() -> list:
    """Problem SIZES only (B7): upstream's six benchmark shapes, BT=64."""
    return [{"B": b, "T": t, "H": h, "BT": 64} for (b, t, h) in (
        (1, 8192, 96), (2, 16384, 16), (4, 2048, 16),
        (4, 4096, 64), (8, 2048, 32), (8, 1024, 8))]


# --- tiling (B13) ----------------------------------------------------------------
# num_warps 1/2/4/8 -- upstream autotunes exactly this list, fla/ops/utils/cumsum.py:24-31.
# num_stages is NOT an axis: the kernel body has no loop and no tl.dot, so the pipeliner
# has nothing to overlap and it never reaches the launch.
def get_tiling_configs() -> list:
    """Launch knobs only (B16); num_warps reaches the launch (B13.5)."""
    return [{"num_warps": w} for w in (1, 2, 4, 8)]


def make_inputs(test_config: dict) -> dict:
    """Allocate the gate tensor. No timing, no launching."""
    B, T, H = test_config["B"], test_config["T"], test_config["H"]
    torch.manual_seed(0)
    return {
        "g": -torch.rand(B, T, H, device=DEVICE, dtype=DTYPE) * 0.1,
        "BT": test_config["BT"],
    }






def _timing_stats(all_ms, warmup_ms, rep_ms):
    us = sorted(t * 1000.0 for t in all_ms)
    p50 = statistics.median(us)
    if len(us) > 1:
        p90 = statistics.quantiles(us, n=10, method="inclusive")[8]
        std = statistics.stdev(us)
    else:
        p90, std = us[0], 0.0
    return {
        "latency_us": round(p50, 2),        # headline = p50 (robust; see docstring)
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
        raise ValueError(
            f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
            f"got begin={begin}, end={end}")
    return work_units[begin:end]
def emit_record(fh, record):
    """追加一条原来源 JSONL 记录并刷新。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()



def bench(test_config: dict, tiling_config: dict) -> dict:
    """计时完整定长 wrapper，含输出分配、参数准备与单内核 launch。"""
    inputs = make_inputs(test_config)

    def run():
        chunk_local_cumsum_scalar(inputs["g"], inputs["BT"],
                                  num_warps=tiling_config["num_warps"])

    return {**timed_run(run), "data_type": DTYPE_NAME[DTYPE]}






def make_record(test_config, tiling_config, result=None, error=None):
    """Single place that assembles a record, so identity keys cannot drift."""
    rec = {
        "test_config": {"params": dict(test_config), "source": "default",
                        "provenance_tier": SHAPE_PROVENANCE[0],
                        "provenance_ref": SHAPE_PROVENANCE[1]},
        "tiling_config": {"params": dict(tiling_config), "source": "default"},
    }
    if error is not None:
        rec["error"] = str(error)[:200]
        return rec
    rec.update(result)
    rec["tested_at"] = datetime.now(timezone.utc).isoformat()
    rec["kernel_name"] = TARGET_KERNEL
    rec["entrypoint"] = ENTRYPOINT
    rec["trigger"] = {"description": TRIGGER}
    rec["launched_kernels"] = LAUNCHED_KERNELS
    return rec


def main():
    parser = argparse.ArgumentParser(description=f"Bench {TARGET_KERNEL}")
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    units = select_work_units(
        build_work_units(get_test_configs(), get_tiling_configs()),
        args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl"
             if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        try:
            rec = make_record(tc, til, result=bench(tc, til))
        except Exception as e:  # one bad combo must not lose the whole shard
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{e!r}", file=sys.stderr)
            continue
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            label = f"{str(tc):<30} {str(til):<12}"
            print(f"{label} p50={rec['latency_p50_us']:>9.2f}us  "
                  f"p90={rec['latency_p90_us']:>9.2f}us  "
                  f"n={rec['n_runs']}")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
