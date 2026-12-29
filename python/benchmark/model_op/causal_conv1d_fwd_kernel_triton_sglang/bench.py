# SPDX-License-Identifier: Apache-2.0
# 修改说明：增加固定来源与许可路径；删除内部辅助说明，修正 wrapper 测量范围，保留 benchmark 行为。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c；许可全文：../licenses/Apache-2.0.txt。
# 内核适配归属及 BSD 许可见 source.py 和 ../NOTICE；本实例未验收为 CI 默认实例。
"""SGLang continuous-batching causal conv1d 的 silu 融合路径 benchmark。

计时对象为 causal_conv1d_fn 完整 wrapper 调用，包含输出分配、varlen 元数据准备
及一次 _causal_conv1d_fwd_kernel launch，不能称为纯 kernel 时间。
输入及 cache 张量在计时闭包外分配；每次调用仍会更新 conv_states。

固定 MR wrapper 将 num_warps/num_stages 传递到 launch；BLOCK_M=8、BLOCK_N=256
仍是固定值。保留原 MR 的参数扫描与计时函数，不用于独立 CI 的固定 Event 协议。
原来源行号均指固定 MR 的 source.py，不是当前增加归属说明后的行号。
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
from source import causal_conv1d_fn, PAD_SLOT_ID

TARGET_KERNEL = "_causal_conv1d_fwd_kernel"
ENTRYPOINT = "causal_conv1d_fn"
TRIGGER = "sglang continuous-batching causal conv1d forward with silu activation, varlen query_start_loc path, no initial state (source.py:407 wrapper -> one _causal_conv1d_fwd_kernel launch)"
LAUNCHED_KERNELS = ["_causal_conv1d_fwd_kernel"]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.bfloat16   # upstream varlen test itype (test_causal_conv1d.py:279).
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
DEVICE = triton.runtime.driver.active.get_active_torch_device()

# Shape origin (B27). Upstream ships no causal_conv1d benchmark; the only place upstream
# fixes shape lists for this kernel is its own varlen test.
SHAPE_PROVENANCE = (
    "upstream_test",
    "tests/kernels/mamba/test_causal_conv1d.py:279-287 (test_causal_conv1d_varlen) "
    "parametrize, verbatim: batch [4,10] :286, dim [64,4096] :284, seqlen [8,249,4096] :283, "
    "width [4] :282, silu_activation [True] :280, itype [torch.bfloat16] :279",
)
SHAPE_PROVENANCE_OVERRIDES = {}


# Shapes: upstream's varlen-test parametrize lists, verbatim, from
# tests/kernels/mamba/test_causal_conv1d.py:279-287. Tier upstream_test in SHAPE_PROVENANCE.
def get_test_configs():
    """Problem SIZES only (B7). Key set {batch, dim, seqlen, width}."""
    return [
        {"batch": b, "dim": d, "seqlen": T, "width": 4}
        for b in (4, 10)
        for d in (64, 4096)
        for T in (8, 249, 4096)
    ]


# B13 -- num_warps: upstream never passes it (source.py:582 threads it through so caller
#     can reach it), so Triton's default 4 is what upstream runs; swept 2/4/8 around it.
# B13 -- num_stages: upstream fixed at 2 (source.py:582 threads it through so caller can
#     reach it, upstream cell = 2 stays in the sweep). Real axis because the kernel has a
#     run-time token loop for the pipeliner (source.py:349).
# NOT AN AXIS -- BLOCK_M, BLOCK_N: wrapper hardwires 8 and 256 (source.py:579-580) and
#     does not expose them to the caller.
def get_tiling_configs():
    """Launch knobs only (B16); both reach the launch through the wrapper (B13.5)."""
    return [
        {"num_warps": nw, "num_stages": ns}
        for nw in (2, 4, 8)
        for ns in (1, 2, 3, 4)
    ]


# 保留固定 MR 的公共计时与切片函数；不用于独立 CI 验收。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """将毫秒原始样本转换为微秒统计字段。"""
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
        # 仅作为本地报告的低采样标记。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """按 test、tiling 顺序展开供切片使用。"""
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



def bench(test_config, tiling_config):
    """Build the varlen inputs, then one causal_conv1d_fn call (one kernel launch)."""
    batch = test_config["batch"]
    dim = test_config["dim"]
    seqlen = test_config["seqlen"]
    width = test_config["width"]
    nw = tiling_config["num_warps"]
    ns = tiling_config["num_stages"]

    torch.manual_seed(0)
    cu_seqlen = batch * seqlen
    x = torch.randn(dim, cu_seqlen, dtype=DTYPE, device=DEVICE).contiguous()
    x = x.t().contiguous().t()
    weight = torch.randn(dim, width, dtype=DTYPE, device=DEVICE).contiguous()
    bias = torch.randn(dim, dtype=DTYPE, device=DEVICE)
    conv_states = torch.zeros(batch + 1, dim, width - 1, dtype=DTYPE, device=DEVICE)
    query_start_loc = torch.arange(0, (batch + 1) * seqlen, seqlen,
                                   dtype=torch.int32, device=DEVICE)
    seq_lens_cpu = [seqlen] * batch
    cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device=DEVICE)
    has_initial_state = torch.zeros(batch, dtype=torch.bool, device=DEVICE)

    def run():
        # wrapper 不改写 x，但会分配输出；计时包含该分配，不另加输入 clone。
        causal_conv1d_fn(
            x=x, weight=weight, bias=bias, conv_states=conv_states,
            query_start_loc=query_start_loc, seq_lens_cpu=seq_lens_cpu,
            cache_indices=cache_indices, has_initial_state=has_initial_state,
            activation="silu", pad_slot_id=PAD_SLOT_ID,
            num_warps=nw, num_stages=ns,
        )

    return timed_run(run)


def make_record(test_config, tiling_config, result):
    """One place builds the record, so the sharded and unsharded paths cannot drift."""
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tuple(sorted(test_config.items())), SHAPE_PROVENANCE)
    return {
        "test_config": {"params": dict(test_config), "source": "default",
                        "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"params": dict(tiling_config), "source": "default"},
        **{k: result[k] for k in ("latency_us", "latency_p50_us", "latency_p90_us",
                                  "latency_std_us", "n_runs", "warmup_ms", "rep_ms")
           if k in result},
        "data_type": DTYPE_NAME[DTYPE],
        "tested_at": datetime.now(timezone.utc).isoformat(),
        "kernel_name": TARGET_KERNEL,
        "entrypoint": ENTRYPOINT,
        "trigger": {"description": TRIGGER},
        "launched_kernels": LAUNCHED_KERNELS,
    }


def main():
    parser = argparse.ArgumentParser(description=f"Bench {TARGET_KERNEL}")
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--begin', type=int, default=None)
    parser.add_argument('--end', type=int, default=None)
    args = parser.parse_args()

    units = select_work_units(
        build_work_units(get_test_configs(), get_tiling_configs()),
        args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl"
             if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        try:
            rec = make_record(tc, til, bench(tc, til))
        except Exception as exc:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
            continue

        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{tc} {til} p50={rec['latency_us']:>10.2f}us n={rec['n_runs']}")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
