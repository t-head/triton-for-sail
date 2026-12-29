# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# Kernel: _attn_bwd
# Instance: attn_bwd_triton_basic
# 修改：补归属，清理内部辅助、历史观测和失效行号，只改说明与provenance。
"""Backward完整wrapper计时：输出/delta分配、Torch预缩放K、preprocess和backward。
不是单独_attn_bwd时间。计时外Torch分块参考生成o/base-2 LSE。
保留6shape ×42调度、原do_bench、失败跳过和全部失败不显式失败退出。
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
from source import attention_bwd

TARGET_KERNEL = "_attn_bwd"
ENTRYPOINT = "attention_bwd"
TRIGGER = "full wrapper: allocations, Torch K prescaling, preprocess and backward"
LAUNCHED_KERNELS = ["_attn_bwd_preprocess", "_attn_bwd"]
BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4
DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
DEVICE = triton.runtime.driver.active.get_active_torch_device()
SHAPE_PROVENANCE = (
    "self_chosen",
    "fixed MR causal-only six shapes; historical PPU fork 27442a8 driver declaration not directly verified")
SHAPE_PROVENANCE_OVERRIDES = {}


def get_test_configs():
    return [{"Z": 4, "H": 32, "N_CTX": n, "HEAD_DIM": d, "causal": True} for d in (64, 128) for n in (1024, 2048, 4096)]


def get_tiling_configs():
    """保留固定MR网格；BN1/BM2联动以匹配同一pid覆盖，无任意调度保证。"""
    grid = [{"BLOCK_M1": bm1, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": bn2, "num_warps": w, "num_stages": s}
            for bm1 in (32, 64)
            for bn2 in (32, 64)
            for s in (2, 3, 4, 7)
            for w in (4, 8)]
    base = grid[0]
    seen = {tuple(sorted(c.items())) for c in grid}
    extensions = [dict(base, BLOCK_N1=v, BLOCK_M2=v) for v in (64, 256)]
    for axis, values in (("BLOCK_M1", (16, 128)), ("BLOCK_N2", (16, 128)), ("num_warps", (2, 16)), ("num_stages", (1,
                                                                                                                   8))):
        extensions += [dict(base, **{axis: v}) for v in values]
    for cfg in extensions:
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            grid.append(cfg)
    return grid


def make_inputs(test_config):
    """计时外分块Torch参考生成o及base-2 LSE，不启动目标kernel。"""
    Z, H = test_config["Z"], test_config["H"]
    N_CTX, D = test_config["N_CTX"], test_config["HEAD_DIM"]
    causal = test_config["causal"]
    sm_scale, log2e, ref_chunk = 1.3, 1.4426950408889634, 512
    q = torch.randn((Z, H, N_CTX, D), dtype=DTYPE, device=DEVICE)
    k = torch.randn((Z, H, N_CTX, D), dtype=DTYPE, device=DEVICE)
    v = torch.randn((Z, H, N_CTX, D), dtype=DTYPE, device=DEVICE)
    do = torch.randn((Z, H, N_CTX, D), dtype=DTYPE, device=DEVICE)
    o = torch.empty_like(q)
    M = torch.empty((Z, H, N_CTX), dtype=torch.float32, device=DEVICE)
    kf, vf = k.float(), v.float()
    for start in range(0, N_CTX, ref_chunk):
        stop = min(start + ref_chunk, N_CTX)
        qk = torch.matmul(q[:, :, start:stop].float(), kf.transpose(-2, -1)) * sm_scale
        if causal:
            rows = torch.arange(start, stop, device=DEVICE)[:, None]
            cols = torch.arange(N_CTX, device=DEVICE)[None, :]
            qk = qk.masked_fill(cols > rows, float("-inf"))
        M[:, :, start:stop] = torch.logsumexp(qk, dim=-1) * log2e
        o[:, :, start:stop] = torch.matmul(torch.softmax(qk, dim=-1), vf).to(DTYPE)
    return q, k, v, o, do, M


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原舍入微秒和样本标准差。"""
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
    """原do_bench一次补采替换首组，MAX_REP_PASSES不形成循环。"""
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
    """输入参考在计时外，完整wrapper在闭包内。"""
    Z, H = test_config["Z"], test_config["H"]
    N_CTX, D = test_config["N_CTX"], test_config["HEAD_DIM"]
    causal = test_config["causal"]
    sm_scale = 1.3
    q, k, v, o, do, M = make_inputs(test_config)

    def run():
        attention_bwd(
            q,
            k,
            v,
            o,
            do,
            M,
            sm_scale,
            causal,
            D,
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
            BLOCK_M1_OVERRIDE=tiling_config["BLOCK_M1"],
            BLOCK_N1_OVERRIDE=tiling_config["BLOCK_N1"],
            BLOCK_M2_OVERRIDE=tiling_config["BLOCK_M2"],
            BLOCK_N2_OVERRIDE=tiling_config["BLOCK_N2"],
        )

    stats = timed_run(run, warmup=25, rep=100)
    flops = 2.0 * 2 * Z * H * N_CTX * N_CTX * D * 2.5
    if causal:
        flops *= 0.5
    tflops = flops * 1e-12 / (stats["latency_p50_us"] * 1e-6)
    return {**stats, "tflops": round(tflops, 2)}


def make_record(test_config, tiling_config, result):
    """保留原记录，局部low_sample不输出。"""
    tc_name = (f"Z{test_config['Z']}_H{test_config['H']}_T{test_config['N_CTX']}"
               f"_D{test_config['HEAD_DIM']}"
               f"_{'causal' if test_config['causal'] else 'noncausal'}")
    til_name = (f"BM1{tiling_config['BLOCK_M1']}_BN1{tiling_config['BLOCK_N1']}"
                f"_BM2{tiling_config['BLOCK_M2']}_BN2{tiling_config['BLOCK_N2']}"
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
            til_label = (f"BM1{til['BLOCK_M1']}_BN1{til['BLOCK_N1']}"
                         f"_BM2{til['BLOCK_M2']}_BN2{til['BLOCK_N2']}"
                         f"_w{til['num_warps']}_s{til['num_stages']}")
            print(f"DROPPED_UNIT\t{tc_label}\t{til_label}\t{exc!r}", file=sys.stderr)
            continue
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{rec['test_config']['name']:<34} "
                  f"{rec['tiling_config']['name']:<44} "
                  f"{rec['tflops']:>8.2f} TFLOPS {rec['latency_us']:>10.1f}us")
    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
