# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# Kernel: _attn_fwd_aiu
# Instance: attn_fwd_aiu_triton_basic
# 修改：补归属、清理内部辅助与历史行号，纠正内联helper和历史来源证据范围。
"""计时一次AIU forward直接launch，输入/输出分配和grid在计时外，stride在闭包内。
保留8个非causal shape、16调度、原一次估算补采、失败跳过与全部失败不显式失败退出。
内联helper不是额外launch；未经硬件验证，不扩大任意尾块或布局支持。
"""
import argparse
import json
import os
import math
import statistics
import sys
from datetime import datetime, timezone

import torch
import triton

sys.path.insert(0, __import__("os").path.dirname(__file__))
from source import _attn_fwd_aiu

TARGET_KERNEL = "_attn_fwd_aiu"
ENTRYPOINT = "_attn_fwd_aiu"
TRIGGER = "direct launch via _attn_fwd_aiu[grid] in bench/test"
LAUNCHED_KERNELS = ["_attn_fwd_aiu"]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20

DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = (
    "upstream_bench",
    "fixed MR declaration: PPU fork 27442a8 attention AIU driver and tutorial; historical private driver not directly verified"
)
SHAPE_PROVENANCE_OVERRIDES = {
    "Z4_H32_T512_D64_noncausal": ("self_chosen", "fixed MR N_CTX=512 below declared historical benchmark floor 1024"),
    "Z4_H32_T512_D128_noncausal": ("self_chosen", "fixed MR N_CTX=512 below declared historical benchmark floor 1024"),
}


def get_test_configs():
    return [{"Z": 4, "H": 32, "N_CTX": n, "HEAD_DIM": d, "causal": False}
            for d in (64, 128)
            for n in (512, 1024, 2048, 4096)]


def get_tiling_configs():
    """保留固定MR网格及过滤；原声明的私有autotune未直接核验，过滤后warps只有4。"""
    return [{"BLOCK_M": bm, "BLOCK_N": bn, "num_warps": w, "num_stages": s}
            for bm in (64, 128)
            for bn in (32, 64)
            for s in (2, 3, 4, 7)
            for w in (4, 8)
            if not (bm * bn < 128 * 128 and w == 8)]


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
    """首组估算一次补采预算，非满足样本下限保证。"""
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


def bench(test_config, tiling_config):
    """预分配张量，计时直接launch。"""
    Z, H = test_config["Z"], test_config["H"]
    N_CTX, HEAD_DIM = test_config["N_CTX"], test_config["HEAD_DIM"]
    causal = test_config["causal"]
    BM, BN = tiling_config["BLOCK_M"], tiling_config["BLOCK_N"]
    sm_scale = 1.3
    stage = 3 if causal else 1

    if BM > N_CTX:
        raise RuntimeError(f"BLOCK_M={BM} > N_CTX={N_CTX}")
    if causal and BM < BN:
        raise RuntimeError(f"causal requires BLOCK_M >= BLOCK_N, got {BM} < {BN}")

    q = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=DTYPE, device=DEVICE)
    k = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=DTYPE, device=DEVICE)
    v = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=DTYPE, device=DEVICE)
    o = torch.empty_like(q)
    M_tensor = torch.empty((Z, H, N_CTX), device=DEVICE, dtype=torch.float32)
    grid = (triton.cdiv(N_CTX, BM), Z * H, 1)

    def run():
        _attn_fwd_aiu[grid](
            q,
            k,
            v,
            sm_scale,
            M_tensor,
            o,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            Z,
            H,
            N_CTX=N_CTX,
            HEAD_DIM=HEAD_DIM,
            BLOCK_M=BM,
            BLOCK_N=BN,
            STAGE=stage,
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
        )

    stats = timed_run(run)
    # 保留原forward QK/PV公式；不代表完整应用FLOPS。
    flops = 2.0 * 2 * Z * H * N_CTX * N_CTX * HEAD_DIM
    if causal:
        flops *= 0.5
    tflops = flops * 1e-12 / (stats["latency_p50_us"] * 1e-6)
    return {**stats, "tflops": round(tflops, 2)}


def make_record(test_config, tiling_config, result):
    """保留原记录，纠正内联helper不是launch。"""
    tc_name = (f"Z{test_config['Z']}_H{test_config['H']}_T{test_config['N_CTX']}"
               f"_D{test_config['HEAD_DIM']}"
               f"_{'causal' if test_config['causal'] else 'noncausal'}")
    til_name = (f"BM{tiling_config['BLOCK_M']}_BN{tiling_config['BLOCK_N']}"
                f"_w{tiling_config['num_warps']}_s{tiling_config['num_stages']}")
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    return {
        "test_config": {
            "name": tc_name, "params": dict(test_config), "source": "default", "provenance_tier": tier,
            "provenance_ref": ref
        },
        "tiling_config": {"name": til_name, "params": dict(tiling_config), "source": "default"},
        **{
            k: result[k]
            for k in ("latency_us", "latency_p50_us", "latency_p90_us", "latency_std_us", "n_runs", "warmup_ms", "rep_ms", "tflops") if k in result
        },
        "data_type": DTYPE_NAME[DTYPE],
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    units = select_work_units(build_work_units(get_test_configs(), get_tiling_configs()), args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        try:
            rec = make_record(tc, til, bench(tc, til))
        except Exception as exc:
            tc_label = (f"Z{tc['Z']}_H{tc['H']}_T{tc['N_CTX']}_D{tc['HEAD_DIM']}"
                        f"_{'causal' if tc['causal'] else 'noncausal'}")
            til_label = (f"BM{til['BLOCK_M']}_BN{til['BLOCK_N']}"
                         f"_w{til['num_warps']}_s{til['num_stages']}")
            print(f"DROPPED_UNIT\t{tc_label}\t{til_label}\t{exc!r}", file=sys.stderr)
            continue
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{rec['test_config']['name']:<34} "
                  f"{rec['tiling_config']['name']:<30} "
                  f"{rec['latency_us']:>10.1f}us {rec['tflops']:>8.2f} TFLOPS")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
