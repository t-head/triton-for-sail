# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补许可与来源，清理内部辅助引用、历史检查和失效行号，仅修正说明与身份文本。
"""AIU MXFP4 5D scale 基准：预构造输入、scale和输出，直接 launch，闭包内求 stride。

保留原三 shape ×144调度、一次估算补采替换首组及原失败路径；不是独立CI固定Event。
TFLOPS 按 2*M*N*K 估算，不包含量化、packing、输出分配或完整应用。
"""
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
from source import block_scale_fp4_matmul_reshape_aiu

TARGET_KERNEL = "block_scale_fp4_matmul_reshape_aiu"
ENTRYPOINT = "block_scale_fp4_matmul_reshape_aiu"
TRIGGER = "direct launch; preallocated tensors; PACK_ALONG_K=True; USE_2D_SCALE_LOAD=True"
LAUNCHED_KERNELS = [TARGET_KERNEL]
BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
DATA_TYPE = "mxfp4"
DEVICE = triton.runtime.driver.active.get_active_torch_device()
SHAPE_PROVENANCE = ("self_chosen",
                    ("generic M/N/K and 5D scale contract; square powers of two selected for tile divisibility; "
                     "same-kernel test is not coverage of all benchmark shapes or schedules"))
# 原 bench 声明调度来自历史 perf 的 get_autotune_config_reshape；私有固定根未直接核验。
# 以下保留固定 MR 实际调度，不保证每项都合法或最优。


def get_test_configs() -> list:
    """自选整块方阵，保留固定 MR 数值。"""
    return [
        {"M": 1024, "N": 1024, "K": 1024},
        {"M": 2048, "N": 2048, "K": 2048},
        {"M": 4096, "N": 4096, "K": 4096},
    ]


def get_tiling_configs() -> list:
    """保留144项本地调度，全部 USE_2D_SCALE_LOAD=True。"""
    return [{
        "BLOCK_M": BM, "BLOCK_N": BN, "BLOCK_K": BK, "GROUP_SIZE_M": G, "USE_2D_SCALE_LOAD": True, "num_warps": w,
        "num_stages": S
    }
            for BM in [128, 256]
            for BN in [128, 256]
            for BK in [128, 256]
            for G in [32, 64, 128]
            for S in [2, 3, 4]
            for w in [4, 8]]


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原毫秒样本转舍入微秒，样本标准差，不用于独立CI原始样本协议。"""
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
    """根据首组样本估算至多一次补采预算，不保证第二组达到下限。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """原 do_bench 路径：若补采，第二组替换首组，不合并或挑最佳。"""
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
        # 仅局部标记；make_record 不输出此字段。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """保留 shape 外层、调度内层顺序。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """连续 [begin,end) 切片。"""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """逐行写入并 flush；保留原行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config: dict, tiling_config: dict) -> dict:
    """只测预分配上的一个 kernel launch，stride 在闭包内求值。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    BM = tiling_config["BLOCK_M"]
    BN = tiling_config["BLOCK_N"]
    BK = tiling_config["BLOCK_K"]
    GROUP_SIZE_M = tiling_config["GROUP_SIZE_M"]
    USE_2D_SCALE_LOAD = tiling_config["USE_2D_SCALE_LOAD"]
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

    a_scale = MXScaleTensor(torch.rand((ceildiv(M, 128), ceildiv(K, 128), 32, 4, 4), device=DEVICE)).data
    b_scale = MXScaleTensor(torch.rand((ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4), device=DEVICE)).data
    output = a.new_empty((M, N), dtype=torch.float32)

    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), )
    raw_kernel = block_scale_fp4_matmul_reshape_aiu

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
            a_scale.stride(0),
            a_scale.stride(1),
            a_scale.stride(2),
            a_scale.stride(3),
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
            GROUP_SIZE_M=GROUP_SIZE_M,
            PACK_ALONG_K=PACK_ALONG_K,
            USE_2D_SCALE_LOAD=USE_2D_SCALE_LOAD,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    stats = timed_run(run)
    tflops = 2 * M * N * K * 1e-12 / (stats["latency_us"] * 1e-6)
    stats["tflops"] = round(tflops, 2)
    return stats


def make_record(test_config, tiling_config, result):
    """保留原扁平统计字段和身份信息。"""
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
                     f"_GM{tiling_config['GROUP_SIZE_M']}"
                     f"_w{tiling_config['num_warps']}_s{tiling_config['num_stages']}"),
            "params": {
                "BLOCK_M": tiling_config["BLOCK_M"],
                "BLOCK_N": tiling_config["BLOCK_N"],
                "BLOCK_K": tiling_config["BLOCK_K"],
                "GROUP_SIZE_M": tiling_config["GROUP_SIZE_M"],
                "USE_2D_SCALE_LOAD": tiling_config["USE_2D_SCALE_LOAD"],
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
    parser.add_argument("--json", action="store_true", help="输出原基准 JSONL")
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
                  f"GM={til['GROUP_SIZE_M']} w={til['num_warps']} s={til['num_stages']} | "
                  f"tflops={result['tflops']:.2f} lat_us={result['latency_us']:.1f}")

    if args.json:
        if not records:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
