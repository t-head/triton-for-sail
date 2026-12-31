# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 内部新增基准已获公开授权，完整许可：../../../../LICENSE。
# kernel MIT 版权及全文见 source.py、../licenses/Triton-Tutorial-MIT.txt。
# 修改：补来源许可、清理内部路径/历史行号，保留执行数值和失败路径。
# flat-scale MXFP4 AIU；三自选 shape ×162调度，非独立 CI 启用项。
# 数据/scale量化、输出分配在计时外；直接 launch 包含闭包内 stride求值。
# 原 do_bench 至多一次补采替换首组；JSON全部失败退出1，关闭无finally。
import math
import statistics
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import torch
import triton
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
from source import block_scale_fp4_matmul_aiu

TARGET_KERNEL = "block_scale_fp4_matmul_aiu"
ENTRYPOINT = "block_scale_fp4_matmul_aiu"
TRIGGER = "direct flat-scale AIU launch on preallocated MXFP4 tensors; includes host stride evaluation"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

DATA_TYPE = "mxfp4"
DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = ("self_chosen",
                    ("fixed MR tile-divisible square powers of two; 1024 cubed in same-kernel local tests"))


def get_test_configs() -> list:
    """保留三个自选方阵 workload。"""
    return [
        {"M": 1024, "N": 1024, "K": 1024},
        {"M": 2048, "N": 2048, "K": 2048},
        {"M": 4096, "N": 4096, "K": 4096},
    ]


def get_tiling_configs() -> list:
    """保留固定 MR 网格；历史私有 autotune 声明未直接查证。"""
    return [{"BLOCK_M": BM, "BLOCK_N": BN, "BLOCK_K": BK, "num_warps": w, "num_stages": S}
            for BM in [64, 128, 256]
            for BN in [64, 128, 256]
            for BK in [64, 128, 256]
            for S in [3, 4, 5]
            for w in [4, 8]]


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原毫秒样本转舍入微秒分布。"""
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
    """由首组估计一次补采预算。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留原 do_bench；补采第二组替换首组。"""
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
        # 局部标记不输出到 make_record。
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
    """每条写入后 flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config: dict, tiling_config: dict) -> dict:
    """预分配数据和 flat scales 上的直接 launch。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    BM = tiling_config["BLOCK_M"]
    BN = tiling_config["BLOCK_N"]
    BK = tiling_config["BLOCK_K"]
    num_warps = tiling_config["num_warps"]
    num_stages = tiling_config["num_stages"]

    VEC_SIZE = 32
    PACK_ALONG_K = True
    PACKING_DIM = 1
    ceildiv = lambda a, b: math.ceil(a / b)

    a_mxfp4 = MXFP4Tensor(size=(M, K), device=DEVICE).random()
    a = a_mxfp4.to_packed_tensor(dim=PACKING_DIM)
    b_mxfp4 = MXFP4Tensor(size=(N, K), device=DEVICE).random()
    b = b_mxfp4.to_packed_tensor(dim=PACKING_DIM).T

    a_scale = MXScaleTensor(torch.rand((M, ceildiv(K, VEC_SIZE)), device=DEVICE)).data
    b_scale = MXScaleTensor(torch.rand((N, ceildiv(K, VEC_SIZE)), device=DEVICE)).data
    output = a.new_empty((M, N), dtype=torch.float32)
    stride_scale = a_scale.stride(0)

    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), )
    raw_kernel = block_scale_fp4_matmul_aiu

    def run():
        raw_kernel[grid](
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
            VEC_SIZE,
            BLOCK_M=BM,
            BLOCK_N=BN,
            BLOCK_K=BK,
            PACK_ALONG_K=PACK_ALONG_K,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    stats = timed_run(run)
    tflops = 2 * M * N * K * 1e-12 / (stats["latency_us"] * 1e-6)
    stats["tflops"] = round(tflops, 2)
    return stats


def make_record(test_config, tiling_config, result):
    """保留原 JSON 平铺字段。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    tier, ref = SHAPE_PROVENANCE
    return {
        "test_config": {
            "name": f"M{M}_N{N}_K{K}",
            "params": {"M": M, "N": N, "K": K},
            "source": "default",
            "provenance_tier": tier,
            "provenance_ref": ref,
        },
        "tiling_config": {
            "name": (f"BM{tiling_config['BLOCK_M']}_BN{tiling_config['BLOCK_N']}"
                     f"_BK{tiling_config['BLOCK_K']}"
                     f"_w{tiling_config['num_warps']}_s{tiling_config['num_stages']}"),
            "params": {
                "BLOCK_M": tiling_config["BLOCK_M"],
                "BLOCK_N": tiling_config["BLOCK_N"],
                "BLOCK_K": tiling_config["BLOCK_K"],
                "num_warps": tiling_config["num_warps"],
                "num_stages": tiling_config["num_stages"],
            },
            "source":
            "default",
        },
        "tflops": result["tflops"],
        "data_type": DATA_TYPE,
        "latency_us": result["latency_us"],
        "latency_p50_us": result["latency_p50_us"],
        "latency_p90_us": result["latency_p90_us"],
        "latency_std_us": result["latency_std_us"],
        "n_runs": result["n_runs"],
        "warmup_ms": result["warmup_ms"],
        "rep_ms": result["rep_ms"],
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="输出原 JSON 记录")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    units = select_work_units(build_work_units(get_test_configs(), get_tiling_configs()), args.begin, args.end)

    records = []
    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        try:
            result = bench(tc, til)
            record = make_record(tc, til, result) if args.json else None
        except Exception as exc:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
            continue
        if args.json:
            records.append(record)
            if _fh is not None:
                emit_record(_fh, records[-1])
        else:
            print(f"M={tc['M']} N={tc['N']} K={tc['K']} "
                  f"BM={til['BLOCK_M']} BN={til['BLOCK_N']} BK={til['BLOCK_K']} "
                  f"w={til['num_warps']} s={til['num_stages']} | "
                  f"tflops={result['tflops']:.2f} lat_us={result['latency_us']:.1f}")

    if args.json:
        if not records:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
