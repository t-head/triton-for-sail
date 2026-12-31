# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 内部新增基准已获公开授权，完整许可：../../../../LICENSE。
# 被调用 Triton 内核版权与许可见 source.py、../licenses/Triton-Tutorial-MIT.txt。
# 修改：补来源与许可，清理内部辅助引用及未重验的历史行号；执行数值和失败路径保留。
# 本基准保留原 do_bench，不是独立 CI 的固定 Event/完整性协议。
# 计时为预分配输入/输出上的直接 launch；闭包内仍求值 stride/调度参数。
import sys
import argparse
import json
import os
import math
import statistics
from datetime import datetime, timezone

import torch
import triton
from source import matmul_kernel

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

TARGET_KERNEL = "matmul_kernel"
ENTRYPOINT = "matmul_kernel"
TRIGGER = "direct launch via matmul_kernel[grid] on preallocated tensors; includes host stride evaluation"
LAUNCHED_KERNELS = [TARGET_KERNEL]

DEVICE = triton.runtime.driver.active.get_active_torch_device()

DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

# 保留固定 MR 的 shape 选择；历史短公开提交只作原声明，未重新全文核验。
SHAPE_PROVENANCE = ("upstream_bench",
                    ("historically declared 03-matrix-multiplication.py x_vals=[128*i for i in range(2,33)], "
                     "i=16/32; github.com/triton-lang/triton @ f797708c06; historical reference not reverified"))


def get_test_configs() -> list:
    """保留固定 MR 两个 GEMM workload。"""
    return [
        {"M": 2048, "N": 2048, "K": 2048},
        {"M": 4096, "N": 4096, "K": 4096},
    ]


def get_tiling_configs() -> list:
    """原16候选加逐轴本地扩展，不保证所有调度已在设备验收。"""
    upstream = [
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8,
            "num_stages": 3
        },
        {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 2, "num_stages":
            5
        },
        {
            "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_warps": 2, "num_stages":
            5
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 8,
            "num_stages": 3
        },
        {
            "BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8,
            "num_stages": 3
        },
        {
            "BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8,
            "num_stages": 3
        },
        {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
        {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 4,
            "num_stages": 4
        },
    ]
    extensions = {
        "BLOCK_SIZE_M": (16, 512),
        "BLOCK_SIZE_N": (16, 512),
        "BLOCK_SIZE_K": (16, 256),
        "GROUP_SIZE_M": (1, 4, 16),
        "num_warps": (1, 16),
        "num_stages": (1, 2, 6),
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


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原毫秒样本转舍入微秒统计；std 为样本标准差。"""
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
    """从首组估计至多一次补采预算。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留至多一次补采，第二组替换首组；不同于独立 CI。"""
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
        # 局部标记不在 make_record 输出字段中。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """保留 test × tiling 顺序。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """连续切片，不在基准内自动续跑。"""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """每条 JSONL 写入后 flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config: dict, tiling_config: dict) -> dict:
    """计时预分配张量上的直接 launch。"""
    M, N, K = test_config["M"], test_config["N"], test_config["K"]
    BM = tiling_config["BLOCK_SIZE_M"]
    BN = tiling_config["BLOCK_SIZE_N"]

    a = torch.randn((M, K), device=DEVICE, dtype=DTYPE)
    b = torch.randn((K, N), device=DEVICE, dtype=DTYPE)
    c = torch.empty((M, N), device=DEVICE, dtype=DTYPE)

    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), )

    def run():
        matmul_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=tiling_config["BLOCK_SIZE_K"],
            GROUP_SIZE_M=tiling_config["GROUP_SIZE_M"],
            ACTIVATION="",
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
        )

    stats = timed_run(run, warmup=25, rep=100)
    ms = stats['latency_p50_us'] / 1000.0
    # 保留 GEMM FLOPS 公式，不含激活。
    tflops = 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return {**stats, 'tflops': round(tflops, 2), 'data_type': DTYPE_NAME[DTYPE]}


def make_record(test_config, tiling_config, result):
    """保留原 JSON 字段，不作为独立 CI 成功协议。"""
    tc_name = "M{M}_N{N}_K{K}".format(**test_config)
    til_name = ("BM{BLOCK_SIZE_M}_BN{BLOCK_SIZE_N}_BK{BLOCK_SIZE_K}"
                "_GM{GROUP_SIZE_M}_w{num_warps}_s{num_stages}").format(**tiling_config)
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
                  f"{rec['tiling_config']['name']:<40} "
                  f"{rec['tflops']:>8.2f} TFLOPS {rec['latency_us']:>10.1f}us")

    if args.json:
        if errors:
            print(json.dumps(errors, indent=2), file=sys.stderr)
        if not records:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
