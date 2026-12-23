# SPDX-License-Identifier: Apache-2.0
# 修改说明：删除内部辅助脚本的路径说明，纠正 wrapper 测量包含输出分配的说明。
# 独立 CI 不执行本文件计时；使用冻结可信 main 的 measurement.py。
"""bench.py for vLLM's batch-invariant _rms_norm_kernel.

Timed through the wrapper rms_norm, including output allocation and one _rms_norm_kernel
launch (one program per row); the wrapper call is the whole timed region.
B11 metric: latency only. vLLM ships no benchmark for this kernel and defines no byte
formula, so none is reported -- the previous gbps counted "3 reads + 1 write" of x, a pass
count assumed rather than measured, which is the counter-example B11 names. Real HBM
bandwidth comes from NCU's dram__throughput counters into the perf_metrics sidecar.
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
from source import rms_norm

# Sharding stays off unless a round exceeds 600s (B20).
BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

TARGET_KERNEL = "_rms_norm_kernel"
ENTRYPOINT = "rms_norm"
TRIGGER = "bench calls rms_norm(x, weight); the wrapper launches _rms_norm_kernel once per row"
LAUNCHED_KERNELS = ["_rms_norm_kernel"]
DATA_TYPE = "fp16"

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# Shape provenance (B27/B27.1): upstream_test. vLLM's own test for THIS kernel parametrises both
# dimensions directly, and the four batch_size=64 rows below are taken from it verbatim. The two
# larger token counts extend its batch_size axis (the test stops at 64 because it checks
# determinism, not throughput) and are declared self_chosen per row in the overrides.
SHAPE_PROVENANCE = ("upstream_test",
                    "tests/v1/determinism/test_rms_norm_batch_invariant.py:24-25 "
                    "(test_rms_norm_batch_invariant_vs_standard) parametrize, verbatim: "
                    "batch_size [1, 4, 16, 64] :24, hidden_size [512, 2048, 4096, 8192] :25")
SHAPE_PROVENANCE_OVERRIDES = {
    # hidden_size is still the test's own value; only the token count is ours.
    "B1024_H4096": ("self_chosen",
                    "extends the batch_size axis of "
                    "tests/v1/determinism/test_rms_norm_batch_invariant.py:24 past its "
                    "largest value (64); hidden_size 4096 is verbatim from :25"),
    "B4096_H8192": ("self_chosen",
                    "extends the batch_size axis of "
                    "tests/v1/determinism/test_rms_norm_batch_invariant.py:24 past its "
                    "largest value (64); hidden_size 8192 is verbatim from :25"),
}


# Shapes: batch_size and hidden_size come from vLLM's own test for this kernel,
# tests/v1/determinism/test_rms_norm_batch_invariant.py:24-25. The last two rows extend its
# batch_size axis and carry a self_chosen override, see SHAPE_PROVENANCE_OVERRIDES.
def get_test_configs() -> list:
    return [
        {"batch_size": 64, "hidden_size": 512},
        {"batch_size": 64, "hidden_size": 2048},
        {"batch_size": 64, "hidden_size": 4096},
        {"batch_size": 64, "hidden_size": 8192},
        {"batch_size": 1024, "hidden_size": 4096},
        {"batch_size": 4096, "hidden_size": 8192},
    ]


# B13, both axes:
#   BLOCK_SIZE: upstream writes the literal 1024 and never varies it
#     (vllm/model_executor/layers/batch_invariant.py:869, used at the launch :871). The kernel
#     walks the reduced axis as `range(0, N, BLOCK_SIZE)` with masked loads, so any power of two
#     is legal; the grid contains 1024 and crosses it in both directions.
#   num_warps: upstream never passes it at that launch site (:871-...), so every upstream launch
#     ran at Triton's default 4. 1 is the floor a launch can have, 16 is past anything upstream
#     uses, and 4 is in the grid.
def get_tiling_configs() -> list:
    return [
        {"BLOCK_SIZE": bs, "num_warps": w}
        for bs in (128, 256, 512, 1024, 2048, 4096)
        for w in (1, 2, 4, 8, 16)
    ]


# 保留固定 MR 的公共计时与切片函数；不用于独立 CI 的验收。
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
        "latency_us": round(p50, 2),        # headline = p50 (robust; see docstring)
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
    """Time `fn`, retrying once with a larger budget when samples are sparse."""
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
        # Local-only marker for reports; DB consumers derive it from n_runs.
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """Legacy expansion order, flattened. Keep this order stable: it is the shard axis."""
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
    """追加一条 JSONL 记录并 flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()



def make_inputs(test_config: dict) -> dict:
    rows, cols = test_config["batch_size"], test_config["hidden_size"]
    x = torch.randn(rows, cols, device=DEVICE, dtype=torch.float16)
    weight = torch.randn(cols, device=DEVICE, dtype=torch.float16)
    return {"x": x, "weight": weight}


def bench(test_config: dict, tiling_config: dict) -> dict:
    """Tensors first, then one wrapper call (one kernel launch) inside the timed region."""
    inputs = make_inputs(test_config)
    x, weight = inputs["x"], inputs["weight"]
    nw = tiling_config["num_warps"]
    bs = tiling_config["BLOCK_SIZE"]

    def run():
        rms_norm(x, weight, num_warps=nw, block_size=bs)

    stats = timed_run(run, warmup=25, rep=100)
    return stats


def make_record(test_config: dict, tiling_config: dict, result: dict) -> dict:
    """One place builds the record, so the labels and identity keys cannot drift."""
    tc_name = "B{batch_size}_H{hidden_size}".format(**test_config)
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    til_name = "BS{BLOCK_SIZE}_w{num_warps}".format(**tiling_config)
    return {
        "test_config": {"name": tc_name, "params": test_config, "source": "default",
                        "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"name": til_name, "params": tiling_config, "source": "default"},
        **{k: result[k] for k in ('latency_us', 'latency_p50_us', 'latency_p90_us',
                                  'latency_std_us', 'n_runs', 'warmup_ms', 'rep_ms')
           if k in result},
        "data_type": DATA_TYPE,
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    results = []
    errors = []
    _units = build_work_units(get_test_configs(), get_tiling_configs())
    _units = select_work_units(_units, args.begin, args.end)
    _name = (f"bench_result_{args.begin}_{args.end}.jsonl"
             if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in _units:
        tc_label = "B{batch_size}_H{hidden_size}".format(**tc)
        til_label = "BS{BLOCK_SIZE}_w{num_warps}".format(**til)
        try:
            r = bench(tc, til)
        except Exception as e:
            print(f"DROPPED_UNIT\t{tc_label}\t{til_label}\t{e}", file=sys.stderr)
            if args.json:
                errors.append({
                    "test_config": {"name": tc_label, "params": tc, "source": "default"},
                    "tiling_config": {"name": til_label, "params": til, "source": "default"},
                    "data_type": DATA_TYPE,
                    "error": str(e),
                })
            else:
                print(f"{tc_label:<28} {til_label:<24} FAILED: {e}")
            continue
        if args.json:
            results.append(make_record(tc, til, r))
            if _fh is not None:
                emit_record(_fh, results[-1])
        else:
            print(f"{tc_label:<28} {til_label:<24} {r['latency_us']:>10.2f}us")

    if args.json:
        if errors:
            print(json.dumps(errors, indent=2), file=sys.stderr)
        if not results:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
