# SPDX-License-Identifier: Apache-2.0
# 修改说明：删除内部辅助脚本路径说明；明确原 wrapper 测量包含输出分配。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c；许可全文：../licenses/Apache-2.0.txt。
# 本实例未验收为 CI 默认实例，不通过本文件启用额外 CI 配置。
"""bench.py for vLLM's batch-invariant bmm_kernel.

Timed through the wrapper bmm_batch_invariant, which allocates output and performs exactly one
bmm_kernel launch; the wrapper, including output allocation, is the whole timed region.
B11 metric: tflops from 2*B*M*N*K, the GEMM FLOP count vLLM itself reports for GEMMs
(benchmarks/kernels/benchmark_fp8_gemm.py:97 labels its axis "TFLOP/s"), because the kernel
is compute-bound tiled matmul rather than a streaming pass.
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
from source import bmm_batch_invariant

# Sharding stays off unless a round exceeds 600s (B20).
BENCH_SHARD_SIZE = 0
MIN_RUNS = 20


TARGET_KERNEL = "bmm_kernel"
ENTRYPOINT = "bmm_batch_invariant"
TRIGGER = "bench calls bmm_batch_invariant(a, b) on (B, M, K) x (B, K, N); the wrapper launches the tiled bmm kernel"
LAUNCHED_KERNELS = ["bmm_kernel"]
DATA_TYPE = "fp16"


DEVICE = triton.runtime.driver.active.get_active_torch_device()

# Shape provenance (B27/B27.1): self_chosen. vLLM ships no bmm benchmark, and its bmm
# determinism test only exercises toy sizes (largest 4x32x64 @ 4x64x16,
# tests/v1/determinism/test_matmul_batch_invariant.py:23-48), so no upstream location
# states these shapes. Only the widths trace upstream.
SHAPE_PROVENANCE = ("self_chosen",
                    "N/K widths are Llama-3.1-8B GEMM shapes from vLLM's own weight table, "
                    "benchmarks/kernels/weight_shapes.py:52-57 (entries are [K, N]); batch "
                    "B=4 and the token counts M are chosen here -- vLLM ships no bmm "
                    "benchmark and its bmm test uses toy shapes "
                    "(tests/v1/determinism/test_matmul_batch_invariant.py:23-48)")
SHAPE_PROVENANCE_OVERRIDES = {}   # every row is the same tier and the same reference


# Shapes: N/K from benchmarks/kernels/weight_shapes.py:52-57 ([4096, 6144], [4096, 4096],
# [14336, 4096] as [K, N]); B=4 and M self-chosen, see SHAPE_PROVENANCE.
def get_test_configs() -> list:
    return [
        {"B": 4, "M": 1024, "N": 4096, "K": 4096},
        {"B": 4, "M": 4096, "N": 6144, "K": 4096},
        {"B": 4, "M": 128, "N": 4096, "K": 14336},
    ]


# B13. Upstream ships one fixed config per dtype and never searches it, in the bmm wrapper
# at vllm/model_executor/layers/batch_invariant.py:673-695:
#   BLOCK_SIZE_M 128 (:682), BLOCK_SIZE_K 64 (:684), num_stages 3 (:685), num_warps 8 (:686),
#   BLOCK_SIZE_N = _fp16_block_size_n = 256 for fp16 (:683, value at :894).
# This bench measures fp16, so 256 is the point that must be in the grid; every axis
# contains upstream's value and crosses it in both directions.
def get_tiling_configs() -> list:
    return [
        {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
         "num_warps": w, "num_stages": st}
        for bm in (64, 128, 256)
        for bn in (128, 256, 512)
        for bk in (32, 64, 128)
        for w in (4, 8, 16)
        for st in (2, 3, 4)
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
    B, M, N, K = (test_config[k] for k in ("B", "M", "N", "K"))
    a = torch.randn(B, M, K, device=DEVICE, dtype=torch.float16)
    b = torch.randn(B, K, N, device=DEVICE, dtype=torch.float16)
    return {"a": a, "b": b, "flops": 2.0 * B * M * N * K}


def bench(test_config: dict, tiling_config: dict) -> dict:
    """Tensors first, then one wrapper call (one bmm_kernel launch) inside the timed region."""
    inputs = make_inputs(test_config)
    a, b = inputs["a"], inputs["b"]
    bm = tiling_config["BLOCK_SIZE_M"]
    bn = tiling_config["BLOCK_SIZE_N"]
    bk = tiling_config["BLOCK_SIZE_K"]
    nw = tiling_config["num_warps"]
    ns = tiling_config["num_stages"]

    def run():
        bmm_batch_invariant(a, b, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                            num_warps=nw, num_stages=ns)

    stats = timed_run(run, warmup=25, rep=100)
    tflops = inputs["flops"] / (stats["latency_p50_us"] * 1e-6) / 1e12
    return {**stats, "tflops": round(tflops, 2)}


def make_record(test_config: dict, tiling_config: dict, result: dict) -> dict:
    """One place builds the record, so the labels and identity keys cannot drift."""
    tc_name = "B{B}_M{M}_N{N}_K{K}".format(**test_config)
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    til_name = ("BM{BLOCK_SIZE_M}_BN{BLOCK_SIZE_N}_BK{BLOCK_SIZE_K}"
                "_w{num_warps}_s{num_stages}").format(**tiling_config)
    return {
        "test_config": {"name": tc_name, "params": test_config, "source": "default",
                        "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"name": til_name, "params": tiling_config, "source": "default"},
        **{k: result[k] for k in ('tflops', 'latency_us', 'latency_p50_us', 'latency_p90_us',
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
        tc_label = "B{B}_M{M}_N{N}_K{K}".format(**tc)
        til_label = ("BM{BLOCK_SIZE_M}_BN{BLOCK_SIZE_N}_BK{BLOCK_SIZE_K}"
                     "_w{num_warps}_s{num_stages}").format(**til)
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
