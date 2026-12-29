# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/chunk_fwd_kernel_h_reduction_triton_fla/bench.py。
# 修改说明：保留固定 MR 原版权、MIT SPDX 和执行行为；增加许可与测量范围，删除内部辅助/数据库说明及历史最佳值理由。
# FLA MIT 全文：../licenses/flash-linear-attention-MIT.txt；已授权内部新增计时辅助适用仓库根 MIT LICENSE。
# 范围：四组 shape × 180 组 tiling；BT=64、fp32，原文没有固定 seed。
# 直接 launch 在预分配 h/g 上计时；reduction 原地修改 h，每次调用不重置，不能视为相同逻辑输入的独立 CI 计时协议。
# 原 do_bench、两位微秒统计、最多一次补采、连续切片和失败组合跳过行为保留；部分组合失败不保证非零退出，未验收为 CI 实例。
# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang
# Bench: chunk_fwd_kernel_h_reduction_triton_fla
# Uses random h for latency — no parallel dependency needed.

import sys
import argparse
import json
import os
from datetime import datetime, timezone

import torch
import triton

from source import chunk_fwd_kernel_h_reduction
import math
import statistics

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20  # 原 benchmark 的最少样本标记。
MAX_REP_PASSES = 4  # 保留原常量；正文只决定一次补采。

TARGET_KERNEL = "chunk_fwd_kernel_h_reduction"
ENTRYPOINT = "chunk_fwd_kernel_h_reduction"
TRIGGER = "mode=default; direct launch from bench"
LAUNCHED_KERNELS = [TARGET_KERNEL]

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 保留固定 MR 的公开 shape 归属说明，不作为已完成独立 CI 验收的证据。
SHAPE_PROVENANCE = ("upstream_bench",
                    "flash-linear-attention benchmarks/ops/registry.py SHAPE_CONFIGS @ 15bab370, verbatim: "
                    "B4_T2048_H16_D128, B8_T1024_H8_D64, B4_T4096_H64_D128, B8_T2048_H32_D256 (D -> K = V)")


def get_test_configs() -> list:
    """保留问题尺寸 {B, T, H, K, V}；D 映射到 K=V，本例没有 split 维度 S。"""
    return [
        {"B": 4, "T": 2048, "H": 16, "K": 128, "V": 128},
        {"B": 8, "T": 1024, "H": 8, "K": 64, "V": 64},
        {"B": 4, "T": 4096, "H": 64, "K": 128, "V": 128},
        {"B": 8, "T": 2048, "H": 32, "K": 256, "V": 256},
    ]


def get_tiling_configs() -> list:
    """保留固定 MR 扫描列表，不公开历史测量最佳值或据其推导新的默认配置。"""
    # 公开固定 chunk_h_parallel.py 的 reduction autotune：
    # BK/BV=[32,64,128]，warps=[2,4,8,16]，stages=[2,3]。
    # MR 另含 BK=16、warps=32、stages=4；这些扩展不代表已通过兼容性验证。
    configs = []
    for BK in [16, 32, 64, 128]:
        for BV in [32, 64, 128]:
            for nw in [2, 4, 8, 16, 32]:
                for ns in [2, 3, 4]:
                    configs.append({
                        "BK": BK,
                        "BV": BV,
                        "num_warps": nw,
                        "num_stages": ns,
                    })
    return configs


# 保留固定 MR 的内联计时、统计和连续切片正文；独立 CI 不调用此 timer。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原逐次毫秒样本转换为两位舍入的微秒统计。"""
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
        # 保留原本地低样本标记；不能据此将该组合计为独立 CI 成功。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """Legacy expansion order, flattened. Shard axis."""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """Contiguous [begin, end) slice; the runner decides the split, not this bench."""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """保留逐行 JSONL 写入与 flush 行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config, tiling_config):
    """Run a single (test_config, tiling_config) combination."""
    # S belongs to the split variants' tiling, not to a shape, and this variant has no
    # split dimension at all -- so it must not appear in test_config.
    if "S" in test_config:
        raise ValueError(
            f"S is not applicable to chunk_fwd_kernel_h_reduction: full-sequence tiling by BT, no split dimension -- got {test_config['S']!r}"
        )
    B = test_config["B"]
    T = test_config["T"]
    H = test_config["H"]
    K = test_config["K"]
    V = test_config["V"]
    BT = 64  # 保留固定 MR 的 chunk_size。
    NT = triton.cdiv(T, BT)
    BK = tiling_config["BK"]
    BV = tiling_config["BV"]
    nw = tiling_config["num_warps"]
    ns = tiling_config["num_stages"]

    # 随机 h 避免依赖 parallel stage，但重复 reduction 会原地改变它；不在 run 内重置。
    h = torch.randn(B, NT, H, K, V, device=DEVICE, dtype=torch.float32)
    g = torch.randn(B, T, H, device=DEVICE, dtype=torch.float32) * 0.1
    # 保留闭包外分配；STORE_FINAL_STATE=False 时不访问 kvt。
    # 开启 final-state 分支时 reduction 读取 kvt、写 ht，并非写入 kvt scratch。
    kvt = torch.empty(B, H, K, V, device=DEVICE, dtype=torch.float32)

    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)

    # 计时区间为一次直接 launch；分配在闭包外，每个 tiling 值显式传入。
    def run():
        chunk_fwd_kernel_h_reduction[(NK, NV, B * H)](
            h=h,
            g=g,
            gk=None,
            gv=None,
            kvt=kvt,
            ht=None,
            cu_seqlens=None,
            chunk_offsets=None,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
            USE_G=True,
            USE_GK=False,
            USE_GV=False,
            STORE_FINAL_STATE=False,
            IS_VARLEN=False,
            num_warps=nw,
            num_stages=ns,
        )

    return timed_run(run, warmup=25, rep=100)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="chunk_fwd_kernel_h_reduction tiling sweep")
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    results = []
    errors = []
    if not args.json:
        print(f"{'test_config':<32} {'tiling_config':<40} {'us':>8}")
        print("-" * 84)

    _units = build_work_units(get_test_configs(), get_tiling_configs())
    _units = select_work_units(_units, args.begin, args.end)
    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, tilc in _units:
        tc_name = f"B{tc['B']}_T{tc['T']}_H{tc['H']}_K{tc['K']}_V{tc['V']}"
        tilc_name = f"BK{tilc['BK']}_BV{tilc['BV']}_w{tilc['num_warps']}_s{tilc['num_stages']}"
        tier, ref = SHAPE_PROVENANCE
        try:
            r = bench(tc, tilc)
            if args.json:
                results.append({
                    "test_config": {
                        "name": tc_name, "params": tc, "source": "default", "provenance_tier": tier, "provenance_ref":
                        ref
                    },
                    "tiling_config": {"name": tilc_name, "params": tilc, "source": "default"},
                    **{
                        k: r[k]
                        for k in ('latency_us', 'latency_p50_us', 'latency_p90_us', 'latency_std_us', 'n_runs', 'warmup_ms', 'rep_ms') if k in r
                    },
                    "data_type": "fp32",
                    "tested_at": datetime.now(timezone.utc).isoformat(),
                    "kernel_name": TARGET_KERNEL,
                    "entrypoint": ENTRYPOINT,
                    "trigger": {"description": TRIGGER},
                    "launched_kernels": LAUNCHED_KERNELS,
                })
        except Exception as e:
            print(f"DROPPED_UNIT\t{tc}\t{tilc}\t{e!r}", file=sys.stderr)
            if args.json:
                errors.append({
                    "test_config": {"name": tc_name, "params": tc, "source": "default"},
                    "tiling_config": {"name": tilc_name, "params": tilc, "source": "default"},
                    "data_type": "fp32",
                    "error": str(e),
                })
            else:
                print(f"{tc_name:<32} {tilc_name:<40} FAILED: {e}")
            continue

        if args.json:
            if _fh is not None:
                emit_record(_fh, results[-1])
        else:
            print(f"{tc_name:<32} {tilc_name:<40} {r['latency_us']:>8.1f}")

    if args.json:
        if errors:
            print(json.dumps(errors, indent=2), file=sys.stderr)
        if not results:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()
