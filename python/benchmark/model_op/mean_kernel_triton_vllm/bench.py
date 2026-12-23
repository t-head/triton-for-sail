# SPDX-License-Identifier: Apache-2.0
# 修改说明：删除内部辅助脚本路径说明；明确原 wrapper 测量包含输出分配。
# 本实例未验收为 CI 默认实例，不通过本文件启用额外 CI 配置。
"""bench.py for vLLM's batch-invariant mean_kernel.

Timed through the wrapper mean_dim, which folds the input into a (M, N, K) view,
allocates output and performs exactly one mean_kernel launch; the wrapper is the whole timed region.
B11 metric: latency only. vLLM ships no benchmark for this kernel and defines no byte
formula, so none is reported -- a bandwidth figure would have to invent its own pass count,
which B11 names as a counter-example. Real HBM bandwidth comes from NCU's dram__throughput
counters into the perf_metrics sidecar, not from bench arithmetic.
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
from source import mean_dim

# Sharding stays off unless a round exceeds 600s (B20).
BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

TARGET_KERNEL = "mean_kernel"
ENTRYPOINT = "mean_dim"
TRIGGER = "bench calls mean_dim(x, dim) on a 2D tensor; the wrapper reshapes to (M, N, K) and launches _mean_kernel"
LAUNCHED_KERNELS = ["mean_kernel"]
DATA_TYPE = "fp16"

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# Shape provenance (B27/B27.1): self_chosen, stated plainly. vLLM has neither a benchmark nor a
# test for this kernel -- tests/v1/determinism/ covers matmul, rms_norm and nvfp4 only -- so
# there is no same-operator upstream location to cite for these sizes.
SHAPE_PROVENANCE = ("self_chosen",
                    "widths 4096 and 14336 are the Llama-3.1-8B hidden and MLP widths in "
                    "vLLM's own weight table, benchmarks/kernels/weight_shapes.py:52-57 "
                    "([4096, 4096] and [14336, 4096]); the token counts are chosen here -- "
                    "vLLM ships no mean/reduction benchmark or test to inherit them from")
SHAPE_PROVENANCE_OVERRIDES = {}   # every row is the same tier and the same reference


# Shapes: D1 from benchmarks/kernels/weight_shapes.py:52-57; D0 self-chosen, see
# SHAPE_PROVENANCE. The key set is {D0, D1, D2, dim} because mean_dim folds every input into a
# rank-3 (M, N, K) view (source.py:88-100), so a rank-2 input is this key set with D2=1; the
# sizes are unchanged from the rows named R1024_C4096_d0 / _d1 and R1024_C14336_d1.
def get_test_configs() -> list:
    return [
        {"D0": 1024, "D1": 4096, "D2": 1, "dim": 0},
        {"D0": 1024, "D1": 4096, "D2": 1, "dim": 1},
        {"D0": 1024, "D1": 14336, "D2": 1, "dim": 1},
    ]


# B13, both axes:
#   BLOCK_SIZE: upstream writes the literal 1024 and never varies it
#     (vllm/model_executor/layers/batch_invariant.py:569, used at the launch :571). The kernel
#     walks the reduced axis as `range(0, N, BLOCK_SIZE)` with masked loads, so any power of two
#     is legal; the grid contains 1024 and crosses it in both directions.
#   num_warps: upstream never passes it at that launch site (:571-...), so every upstream launch
#     ran at Triton's default 4. 1 is the floor a launch can have, 16 is past anything upstream
#     uses, and 4 is in the grid.
def get_tiling_configs() -> list:
    return [
        {"BLOCK_SIZE": bs, "num_warps": w}
        for bs in (128, 256, 512, 1024, 2048, 4096)
        for w in (1, 2, 4, 8, 16)
    ]


# 保留固定 MR 的公共计时与切片函数；不用于独立 CI 验收。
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
    D0, D1, D2, dim = (test_config[k] for k in ("D0", "D1", "D2", "dim"))
    if D2 != 1:
        # The limit is this bench, not the kernel: mean_dim is rank-agnostic and handles D2 > 1
        # correctly, so covering it means building a 3D tensor here plus new measured rows.
        # Without the check a D2 > 1 row would emit records naming a shape never built.
        raise ValueError(
            f"this bench builds a 2D tensor (torch.randn(D0, D1)), so it can only honour "
            f"D2=1; got D2={D2!r}")
    x = torch.randn(D0, D1, device=DEVICE, dtype=torch.float16)
    return {"x": x, "dim": dim}


def bench(test_config: dict, tiling_config: dict) -> dict:
    """Tensors first, then one wrapper call (one kernel launch) inside the timed region."""
    inputs = make_inputs(test_config)
    x, dim = inputs["x"], inputs["dim"]
    nw = tiling_config["num_warps"]
    bs = tiling_config["BLOCK_SIZE"]

    def run():
        mean_dim(x, dim, num_warps=nw, block_size=bs)

    stats = timed_run(run, warmup=25, rep=100)
    return stats


def make_record(test_config: dict, tiling_config: dict, result: dict) -> dict:
    """One place builds the record, so the labels and identity keys cannot drift."""
    tc_name = "D0{D0}_D1{D1}_D2{D2}_dim{dim}".format(**test_config)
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
    try:
        for tc, til in _units:
            tc_label = "D0{D0}_D1{D1}_D2{D2}_dim{dim}".format(**tc)
            til_label = "BS{BLOCK_SIZE}_w{num_warps}".format(**til)
            try:
                r = bench(tc, til)
                rec = make_record(tc, til, r) if args.json else None
            except Exception as e:
                if args.json:
                    errors.append({
                        "test_config": {"name": tc_label, "params": tc, "source": "default"},
                        "tiling_config": {"name": til_label, "params": til, "source": "default"},
                        "data_type": DATA_TYPE,
                        "error": str(e),
                    })
                print(f"DROPPED_UNIT\t{tc_label}\t{til_label}\t{e}", file=sys.stderr)
                if not args.json:
                    print(f"{tc_label:<28} {til_label:<24} FAILED: {e}")
                continue
            if args.json:
                results.append(rec)
                if _fh is not None:
                    emit_record(_fh, rec)
            else:
                print(f"{tc_label:<28} {til_label:<24} {r['latency_us']:>10.2f}us")
    finally:
        if _fh is not None:
            _fh.close()

    if args.json:
        if errors:
            print(json.dumps(errors, indent=2), file=sys.stderr)
        if not results:
            raise SystemExit(1)
