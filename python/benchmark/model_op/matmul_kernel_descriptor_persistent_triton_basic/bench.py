# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补归属、清理内部辅助及历史行号；仅改来源和测量范围说明。
"""device descriptor persistent GEMM直接launch；分配、allocator设置和设备查询在计时外。
保留四shape、设备相关网格/约束probe、原do_bench/一次补采/失败路径。
静态网格不保证全部调度合法，非完整wrapper或端到端模型性能。
"""
import sys
import argparse
import json
import os
import math
import statistics
from datetime import datetime, timezone
from typing import Optional

import torch
import triton
from source import matmul_kernel_descriptor_persistent

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

TARGET_KERNEL = "matmul_kernel_descriptor_persistent"
ENTRYPOINT = "matmul_kernel_descriptor_persistent"
TRIGGER = "direct launch via matmul_kernel_descriptor_persistent[grid] in bench/test"
LAUNCHED_KERNELS = [TARGET_KERNEL]

DEVICE = triton.runtime.driver.active.get_active_torch_device()

DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
SHAPE_PROVENANCE = ("upstream_bench", (
    "fixed MR declaration: 09-persistent-matmul.py M=N=8192,K=512/8192; cross-file GEMM shapes from 03-matrix-multiplication.py; triton-lang/triton f797708c06, not historical private extraction SHA verification"
))


def get_test_configs() -> list:
    """保留固定MR四shape；历史driver声明不是此次完整复现证明。"""
    return [
        {"M": 2048, "N": 2048, "K": 2048},
        {"M": 4096, "N": 4096, "K": 4096},
        {"M": 8192, "N": 8192, "K": 512},
        {"M": 8192, "N": 8192, "K": 8192},
    ]


def get_tiling_configs() -> list:
    """保留原设备分支、逐轴扩展和constraint probes；不作合法性保证。"""
    is_hopper = (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9)

    def _base():
        out = []
        for ws in (False, True):
            flatten = False if (ws and is_hopper) else True
            for bn in (128, 256):
                for bk in (64, 128):
                    for s in (2, 3, 4):
                        for w in (4, 8):
                            for sub in (True, False):
                                if sub and not flatten:
                                    continue
                                out.append({
                                    "BLOCK_SIZE_M": 128,
                                    "BLOCK_SIZE_N": bn,
                                    "BLOCK_SIZE_K": bk,
                                    "GROUP_SIZE_M": 8,
                                    "EPILOGUE_SUBTILE": sub,
                                    "WARP_SPECIALIZE": ws,
                                    "FLATTEN": flatten,
                                    "num_warps": w,
                                    "num_stages": s,
                                })
        return out

    extensions = {
        "BLOCK_SIZE_M": (64, 256),
        "BLOCK_SIZE_N": (64, 512),
        "BLOCK_SIZE_K": (32, 256),
        "GROUP_SIZE_M": (1, 4, 16),
        "num_warps": (2, 16),
        "num_stages": (1, 5, 6, 7),
    }
    constraint_probes = [
        {"WARP_SPECIALIZE": True, "FLATTEN": True, "EPILOGUE_SUBTILE": False},
        {"WARP_SPECIALIZE": True, "FLATTEN": False, "EPILOGUE_SUBTILE": True},
    ]

    grid = _base()
    base = grid[0]
    seen = {tuple(sorted(c.items())) for c in grid}

    def _add(cfg):
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            grid.append(cfg)

    for axis, values in extensions.items():
        for value in values:
            _add(dict(base, **{axis: value}))
    for probe in constraint_probes:
        _add(dict(base, **probe))
    return grid


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """保留原舍入微秒、p90和样本标准差。"""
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
    """首组估算一次补采预算，非满足下限保证。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """原do_bench至多一次补采，第二组替换首组，局部low_sample不输出。"""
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
    """JSONL逐条flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def make_inputs(test_config, tiling_config):
    """输入与输出分配在计时外；B为[N,K]连续布局。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    a = torch.randn((M, K), device=DEVICE, dtype=DTYPE).contiguous()
    b = torch.randn((N, K), device=DEVICE, dtype=DTYPE).contiguous()
    c = torch.empty((M, N), device=DEVICE, dtype=DTYPE).contiguous()
    return a, b, c


def bench(test_config: dict, tiling_config: dict) -> dict:
    """计时预分配张量上的单kernel直接launch。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    BM = tiling_config["BLOCK_SIZE_M"]
    BN = tiling_config["BLOCK_SIZE_N"]
    BK = tiling_config["BLOCK_SIZE_K"]

    a, b, c = make_inputs(test_config, tiling_config)

    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device=DEVICE, dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    NUM_SMS = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    grid = (min(NUM_SMS, triton.cdiv(M, BM) * triton.cdiv(N, BN)), )

    def run():
        matmul_kernel_descriptor_persistent[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=BK,
            GROUP_SIZE_M=tiling_config["GROUP_SIZE_M"],
            EPILOGUE_SUBTILE=tiling_config["EPILOGUE_SUBTILE"],
            NUM_SMS=NUM_SMS,
            WARP_SPECIALIZE=tiling_config["WARP_SPECIALIZE"],
            FLATTEN=tiling_config["FLATTEN"],
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
        )

    stats = timed_run(run, warmup=25, rep=100)
    ms = stats['latency_p50_us'] / 1000.0
    tflops = 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return {**stats, 'tflops': round(tflops, 2), 'data_type': DTYPE_NAME[DTYPE]}


def make_record(test_config, tiling_config, result):
    """保留原记录。"""
    tc_name = "M{M}_N{N}_K{K}".format(**test_config)
    sub = "T" if tiling_config["EPILOGUE_SUBTILE"] else "F"
    ws = "T" if tiling_config["WARP_SPECIALIZE"] else "F"
    fl = "T" if tiling_config["FLATTEN"] else "F"
    til_name = (f"BM{tiling_config['BLOCK_SIZE_M']}_BN{tiling_config['BLOCK_SIZE_N']}"
                f"_BK{tiling_config['BLOCK_SIZE_K']}_GM{tiling_config['GROUP_SIZE_M']}"
                f"_SUB{sub}_WS{ws}_FL{fl}"
                f"_w{tiling_config['num_warps']}_s{tiling_config['num_stages']}")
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
        "data_type": DTYPE_NAME[DTYPE],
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
                  f"{rec['tiling_config']['name']:<58} "
                  f"{rec['tflops']:>8.2f} TFLOPS {rec['latency_us']:>10.1f}us")

    if args.json:
        if errors:
            print(json.dumps(errors, indent=2), file=sys.stderr)
        if not records:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
