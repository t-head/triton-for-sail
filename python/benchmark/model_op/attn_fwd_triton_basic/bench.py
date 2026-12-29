# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 完整许可：../licenses/Triton-Tutorial-MIT.txt；内部新增部分适用 ../../../../LICENSE。
# 固定来源：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 修改：补归属，去历史产物/设备观测/内部辅助/失效行号；只改说明和provenance文本。
"""Descriptor attention forward：输入、输出、host descriptor与allocator设置在计时外。
直接launch；warp_specialize也改变host/raw descriptor路径。不保证全部调度合法。
12shape，非sm90为80调度，sm90过滤后50调度；保留原do_bench及组合失败跳过。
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
from triton.tools.tensor_descriptor import TensorDescriptor
from source import _attn_fwd

TARGET_KERNEL = "_attn_fwd"
ENTRYPOINT = "_attn_fwd"
TRIGGER = "direct launch; preallocated output; host/raw descriptor path depends on device and warp_specialize"
LAUNCHED_KERNELS = [TARGET_KERNEL]
BENCH_SHARD_SIZE = 80
MIN_RUNS = 20
MAX_REP_PASSES = 4
DEVICE = triton.runtime.driver.active.get_active_torch_device()
DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
SHAPE_PROVENANCE = (
    "self_chosen", "fixed MR 12shape subset; original tutorial driver declaration not independently fixed-ref verified")
SHAPE_PROVENANCE_OVERRIDES = {}


def get_test_configs() -> list:
    """保留Z4/H32、两head dim、三长度、两causal；不宣称完整上游driver复现。"""
    return [{"Z": 4, "H": 32, "N_CTX": n, "HEAD_DIM": d, "causal": causal}
            for d in (64, 128)
            for n in (1024, 4096, 16384)
            for causal in (False, True)]


def get_tiling_configs() -> list:
    """保留原sm90过滤、双WS和逐轴扩展，非法组合不提前过滤。"""

    def _keep(cfg):
        try:
            sm90 = (triton.runtime.driver.active.get_current_target().backend == "cuda"
                    and torch.cuda.get_device_capability()[0] == 9)
        except Exception:
            sm90 = False
        if sm90 and cfg["BLOCK_M"] * cfg["BLOCK_N"] < 128 * 128 and cfg["num_warps"] == 8:
            return False
        return True

    grid = [
        cfg for bm in (64, 128) for bn in (32, 64, 128) for s in (2, 3, 4) for w in (4, 8) for ws in (False, True)
        for cfg in ({"BLOCK_M": bm, "BLOCK_N": bn, "warp_specialize": ws, "num_warps": w, "num_stages": s}, )
        if _keep(cfg)
    ]
    base = grid[0]
    seen = {tuple(sorted(c.items())) for c in grid}
    for axis, values in (("BLOCK_M", (32, 256)), ("BLOCK_N", (16, 256)), ("num_warps", (2, 16)), ("num_stages", (1,
                                                                                                                 5))):
        for value in values:
            cfg = dict(base, **{axis: value})
            key = tuple(sorted(cfg.items()))
            if key not in seen:
                seen.add(key)
                grid.append(cfg)
    return grid


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """原舍入微秒统计、样本标准差。"""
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
    """首组估算一次补采预算，不保证第二组满足下限。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """原do_bench一次补采替换首组；不是独立CI固定Event。"""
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
    """固定展开顺序。"""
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
    """原JSONL逐条flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config: dict, tiling_config: dict) -> dict:
    """只测预分配上的forward launch，不包括host descriptor构造。"""

    def is_cuda():
        return triton.runtime.driver.active.get_current_target().backend == "cuda"

    def is_hopper():
        return is_cuda() and torch.cuda.get_device_capability()[0] == 9

    def is_blackwell():
        return is_cuda() and torch.cuda.get_device_capability()[0] == 10

    def supports_host_descriptor():
        return is_cuda() and torch.cuda.get_device_capability()[0] >= 9

    def alloc_fn(size: int, align: int, _):
        return torch.empty(size, dtype=torch.int8, device=DEVICE)

    Z, H = test_config["Z"], test_config["H"]
    N_CTX, HEAD_DIM = test_config["N_CTX"], test_config["HEAD_DIM"]
    causal = test_config["causal"]
    BM, BN = tiling_config["BLOCK_M"], tiling_config["BLOCK_N"]
    warp_specialize = tiling_config["warp_specialize"]
    q = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=DTYPE, device=DEVICE)
    k = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=DTYPE, device=DEVICE)
    v = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=DTYPE, device=DEVICE)
    o = torch.empty_like(q)
    M_tensor = torch.empty((Z, H, N_CTX), device=DEVICE, dtype=torch.float32)
    sm_scale = 1.3
    stage = 3 if causal else 1
    FP8_OUTPUT = False
    IS_HOPPER = is_hopper()
    if supports_host_descriptor() and not (IS_HOPPER and warp_specialize):
        y_dim = Z * H * N_CTX
        desc_q = TensorDescriptor(q, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BM, HEAD_DIM])
        desc_k = TensorDescriptor(k, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BN, HEAD_DIM])
        desc_v = TensorDescriptor(v, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BN, HEAD_DIM])
        desc_o = TensorDescriptor(o, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BM, HEAD_DIM])
    else:
        desc_q, desc_k, desc_v, desc_o = q, k, v, o
    triton.set_allocator(alloc_fn)
    grid = (triton.cdiv(N_CTX, BM), Z * H, 1)
    extra_kern_args = {}
    if is_blackwell() and warp_specialize:
        extra_kern_args["maxnreg"] = 168 if (HEAD_DIM == 128 and DTYPE == torch.float16) else 80

    def run():
        _attn_fwd[grid](
            sm_scale,
            M_tensor,
            Z,
            H,
            desc_q,
            desc_k,
            desc_v,
            desc_o,
            N_CTX=N_CTX,
            HEAD_DIM=HEAD_DIM,
            BLOCK_M=BM,
            BLOCK_N=BN,
            FP8_OUTPUT=FP8_OUTPUT,
            STAGE=stage,
            warp_specialize=warp_specialize,
            IS_HOPPER=IS_HOPPER,
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
            **extra_kern_args,
        )

    stats = timed_run(run, warmup=25, rep=100)
    ms = stats['latency_p50_us'] / 1000.0
    flops = 2.0 * 2 * Z * H * N_CTX * N_CTX * HEAD_DIM
    if causal:
        flops *= 0.5
    tflops = flops * 1e-12 / (ms * 1e-3)
    return {**stats, 'tflops': round(tflops, 2), 'data_type': DTYPE_NAME[DTYPE]}


def make_record(test_config: dict, tiling_config: dict, result: dict) -> dict:
    """原扁平统计；局部low_sample不输出。"""
    tc_name = (f"Z{test_config['Z']}_H{test_config['H']}_T{test_config['N_CTX']}"
               f"_D{test_config['HEAD_DIM']}_" + ("causal" if test_config["causal"] else "noncausal"))
    til_name = (f"BM{tiling_config['BLOCK_M']}_BN{tiling_config['BLOCK_N']}"
                f"_WS{'T' if tiling_config['warp_specialize'] else 'F'}"
                f"_w{tiling_config['num_warps']}_s{tiling_config['num_stages']}")
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    return {
        "test_config": {
            "name": tc_name,
            "params": dict(test_config),
            "source": "default",
            "provenance_tier": tier,
            "provenance_ref": ref,
        },
        "tiling_config": {
            "name": til_name,
            "params": dict(tiling_config),
            "source": "default",
        },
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="输出原基准JSONL")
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
            rec = make_record(tc, til, bench(tc, til))
        except Exception as e:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{e!r}", file=sys.stderr)
            continue
        records.append(rec)
        if _fh is not None:
            emit_record(_fh, records[-1])
        if not args.json:
            print(f"{rec['test_config']['name']:<34} {rec['tiling_config']['name']:<34} "
                  f"{rec['tflops']:>8.2f} TFLOPS {rec['latency_us']:>10.1f}us")
    if args.json:
        if not records:
            raise SystemExit(1)
        if _fh is not None:
            _fh.close()


if __name__ == "__main__":
    main()
