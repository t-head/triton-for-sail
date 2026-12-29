# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可来源，清理内部辅助/历史行号；保留 workload、调度、计时及原失败路径。
"""普通 flat-scale MXFP4：预构造输入、scale和输出后直接 launch，闭包内求 stride。
原 do_bench 至多一次估算补采并替换首组，不是独立 CI 固定 Event 协议。
"""
import sys
import argparse
import json
import os
import math
import statistics
from datetime import datetime, timezone

import torch
import triton
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
from source import block_scale_fp4_matmul

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4
TARGET_KERNEL = "block_scale_fp4_matmul"
ENTRYPOINT = "block_scale_fp4_matmul"
TRIGGER = "direct launch; preallocated tensors; PACK_ALONG_K=True; FP32 output"
LAUNCHED_KERNELS = [TARGET_KERNEL]
DEVICE = triton.runtime.driver.active.get_active_torch_device()
DATA_TYPE = "mxfp4"
SHAPE_PROVENANCE = ("self_chosen",
                    ("square 2048/4096; original bench declared historical private perf ladder "
                     "at triton-ppu 27442a8 v3.6.x_release; that private reference was not directly verified"))


def get_test_configs() -> list:
    """保留两项方阵，不冒称历史私有 ladder 已直接核验。"""
    return [
        {"M": 2048, "N": 2048, "K": 2048},
        {"M": 4096, "N": 4096, "K": 4096},
    ]


def get_tiling_configs() -> list:
    """保留162项原网格加10项逐轴扩展；历史私有 autotune 仅为原声明。"""
    upstream = [{"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "num_warps": w, "num_stages": s}
                for bm in (64, 128, 256)
                for bn in (64, 128, 256)
                for bk in (64, 128, 256)
                for s in (3, 4, 5)
                for w in (4, 8)]
    extensions = {
        "BLOCK_M": (32, 512),
        "BLOCK_N": (32, 512),
        "BLOCK_K": (32, 512),
        "num_warps": (2, 16),
        "num_stages": (2, 6),
    }
    base = upstream[0]
    grid = list(upstream)
    seen = {tuple(sorted(c.items())) for c in grid}
    for axis, values in extensions.items():
        for value in values:
            cfg = dict(base, **{axis: value})
            key = tuple(sorted(cfg.items()))
            if key not in seen:
                seen.add(key)
                grid.append(cfg)
    return grid


def make_inputs(test_config, tiling_config):
    """量化和 packing 在计时外。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    vec_size = 32
    packing_dim = 1
    ceildiv = lambda a, b: math.ceil(a / b)
    a_mxfp4 = MXFP4Tensor(size=(M, K), device=DEVICE).random()
    a = a_mxfp4.to_packed_tensor(dim=packing_dim)
    b_mxfp4 = MXFP4Tensor(size=(N, K), device=DEVICE).random()
    b = b_mxfp4.to_packed_tensor(dim=packing_dim).T
    a_scale = MXScaleTensor(torch.rand((M, ceildiv(K, vec_size)), device=DEVICE)).data
    b_scale = MXScaleTensor(torch.rand((N, ceildiv(K, vec_size)), device=DEVICE)).data
    return a, b, a_scale, b_scale


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原舍入微秒统计与样本标准差。"""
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
    """首组样本估算一次补采预算，不保证补采达到下限。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留原单次补采替换逻辑；MAX_REP_PASSES 不形成四次循环。"""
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
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """保留展开顺序。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """连续切片。"""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """逐条 JSONL 并 flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config: dict, tiling_config: dict) -> dict:
    """计时外构造全部输入输出，直接 launch。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    BM = tiling_config["BLOCK_M"]
    BN = tiling_config["BLOCK_N"]
    a, b, a_scale, b_scale = make_inputs(test_config, tiling_config)
    output = a.new_empty((M, N), dtype=torch.float32)
    stride_scale = a_scale.stride(0)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), )

    def run():
        block_scale_fp4_matmul[grid](
            a,
            b,
            output,
            a_scale,
            b_scale,
            M,
            N,
            K,
            stride_scale,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            output.stride(0),
            output.stride(1),
            32,
            BLOCK_M=BM,
            BLOCK_N=BN,
            BLOCK_K=tiling_config["BLOCK_K"],
            PACK_ALONG_K=True,
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
        )

    stats = timed_run(run, warmup=25, rep=100)
    ms = stats['latency_p50_us'] / 1000.0
    tflops = 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return {**stats, 'tflops': round(tflops, 2), 'data_type': DATA_TYPE}


def make_record(test_config, tiling_config, result):
    """保留扁平统计字段；局部 low_sample 不输出。"""
    tc_name = "M{M}_N{N}_K{K}".format(**test_config)
    til_name = ("BM{BLOCK_M}_BN{BLOCK_N}_BK{BLOCK_K}"
                "_w{num_warps}_s{num_stages}").format(**tiling_config)
    tier, ref = SHAPE_PROVENANCE
    return {
        "test_config": {
            "name": tc_name, "params": dict(test_config), "source": "default", "provenance_tier": tier,
            "provenance_ref": ref
        },
        "tiling_config": {"name": til_name, "params": dict(tiling_config), "source": "default"},
        "tflops": result["tflops"],
        **{
            k: result[k]
            for k in ('latency_us', 'latency_p50_us', 'latency_p90_us', 'latency_std_us', 'n_runs', 'warmup_ms', 'rep_ms') if k in result
        },
        "data_type": DATA_TYPE,
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Bench {TARGET_KERNEL}")
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()
    units = select_work_units(build_work_units(get_test_configs(), get_tiling_configs()), args.begin, args.end)
    records, errors = [], []
    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        try:
            rec = make_record(tc, til, bench(tc, til))
        except Exception as exc:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
            if args.json:
                errors.append(
                    {"test_config": {"params": dict(tc)}, "tiling_config": {"params": dict(til)}, "error": str(exc)})
            else:
                print(f"FAILED: {exc}", file=sys.stderr)
            continue
        records.append(rec)
        if _fh is not None:
            emit_record(_fh, records[-1])
        if not args.json:
            print(f"{rec['test_config']['name']:<24} "
                  f"{rec['tiling_config']['name']:<40} "
                  f"{rec['tflops']:>8.2f} TFLOPS {rec['latency_us']:>10.1f}us")
    if args.json:
        if errors:
            print(json.dumps(errors, indent=2), file=sys.stderr)
        if not records:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
