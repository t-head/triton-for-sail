# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/elementwise_mul_kernel_triton_fla/bench.py。
# 修改说明：增加来源和许可归属，修正单内核范围及失效 source 行号；删除内部辅助引用，保留测量行为。
# 此原 benchmark 不用于独立 CI 的固定 Torch Event 协议，未验收为 CI 实例。
# FLA MIT 全文：../licenses/flash-linear-attention-MIT.txt；内核适配 BSD-2-Clause：../licenses/Liger-Kernel-BSD-2-Clause.txt。
# SPDX-License-Identifier: MIT
"""Bench for elementwise_mul_kernel (flash-linear-attention FLCE backward, in-place scale).

上游公开对照：fla/modules/fused_linear_cross_entropy.py @
15bab370c7bf372feee445a81dc30f9ca7454786，不声明为历史提取 SHA。
内核原地缩放梯度缓冲区，替代重复 backward 中会干扰 autograd 的原地 Torch multiply。
测量范围为一个 elementwise_mul_kernel launch；当前 source.py 只保留这个内核，
没有 host wrapper，由 bench() 自行构造 grid。输入和 scalar 在闭包外分配。
下文 fused_linear_cross_entropy.py 行号属于公开对照，不属于加头部后的本地文件。
仅报告 latency；没有 tl.dot，也没有额外推导的 bytes 指标。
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
from source import elementwise_mul_kernel, MAX_FUSED_SIZE  # noqa: E402

TARGET_KERNEL = "elementwise_mul_kernel"
ENTRYPOINT = "elementwise_mul_kernel"
# 保持单行常量；这里只修正原来源中失效的本地 source 行号。
TRIGGER = "direct launch of the bare @triton.jit, argument-for-argument as fused_linear_cross_entropy.py:427-433 launches it for dx. The kernel has NO constexpr branch at all (source.py kernel body is one masked load, one scalar load, one masked store), so there is exactly one code path and no flag selects it. What the launch site does decide is the two derived numbers: B = min(MAX_FUSED_SIZE, next_power_of_2(H)) (fused_linear_cross_entropy.py:425) and the grid cdiv(N_elements, B), both reproduced in bench() from the test_config. The scalar g is the incoming grad_output; -1.0 is used because the kernel's cost cannot depend on its value and upstream only skips the launch entirely when g == 1.0 (fused_linear_cross_entropy.py:421)"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20  # 原 benchmark 的采样目标，独立 CI 不使用此计时器
MAX_REP_PASSES = 4

# bf16 because the buffer measured is dx, allocated as zeros_like(x) at
# fused_linear_cross_entropy.py:312 from the loss input, which upstream's benchmark builds in
# bf16 (benchmark_cross_entropy.py:39). The kernel is dtype-agnostic -- it only loads, multiplies
# and stores -- so dtype here is purely the traffic width.
DTYPE = torch.bfloat16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = ("upstream_bench",
                    ("upstream_bench: fla's own loss benchmark, reached through the FLCE backward that launches "
                     "this kernel. Upstream fires it three times per backward -- on dx with N = tokens * H "
                     "(fla/modules/fused_linear_cross_entropy.py:427-430), on dw with N = V * H "
                     "(fla/modules/fused_linear_cross_entropy.py:438-441) and on db with N = V "
                     "(fla/modules/fused_linear_cross_entropy.py:448-451). THIS BENCH MEASURES THE dx LAUNCH, "
                     "which is the only one of the three whose size the benchmark sweeps and the only one whose "
                     "dtype matches DTYPE: dx is zeros_like(x) at "
                     "fla/modules/fused_linear_cross_entropy.py:312 and therefore bf16, while dw and db are "
                     "fp32 gradient accumulators (grad_dtype at "
                     "fla/modules/fused_linear_cross_entropy.py:313 with accumulate_grad_in_fp32 defaulting to "
                     "True at fla/modules/fused_linear_cross_entropy.py:290). Mixing them under one data_type "
                     "would file two different traffic widths under one dtype, so the fp32 pair is out of scope "
                     "for this instance rather than silently averaged in. The sizes: "
                     "benchmarks/modules/benchmark_cross_entropy.py:41 fixes B, H, V = 4, 4096, 120000 and "
                     "benchmarks/modules/benchmark_cross_entropy.py:21 sweeps "
                     "x_vals = [128 * 2**i for i in range(0, 8)], so with x = randn(B * T, H) at "
                     "benchmarks/modules/benchmark_cross_entropy.py:43 the dx element count is "
                     "N = 4 * T * 4096 over 8 values from 2097152 to 268435456. The four rows here are the "
                     "T = 256 / 1024 / 4096 / 16384 members, i.e. 4194304 / 16777216 / 67108864 / 268435456 "
                     "elements at D = H = 4096, spanning upstream's range end to end. Nothing outside this set "
                     "is a real dx workload: below N = 2097152 is under upstream's smallest T = 128 -> 512 "
                     "tokens, any D != 4096 has no basis in a benchmark whose H is 4096, and a [V, H]-shaped "
                     "count belongs to the dw launch, not dx. REVERSAL CHECK: N is a flat ELEMENT count -- the "
                     "kernel takes N as a constexpr and masks with `o_x < N` (source.py kernel body), never a 2-D "
                     "shape -- and D is the hidden size, whose only role is "
                     "B = min(MAX_FUSED_SIZE, next_power_of_2(D)), so each row inverts to a token count at a "
                     "4096-wide hidden state"))
SHAPE_PROVENANCE_OVERRIDES = {}

# TILING PROVENANCE (B13). num_warps is the ONLY axis, and that is a property of the launch
# site, not a shortcut:
#   num_warps: fused_linear_cross_entropy.py:432 passes `num_warps=STATIC_WARPS`, which is 32
#     (MR 保留 STATIC_WARPS=32). The sweep contains 32 and crosses down to
#     Triton's default 4 and on to 1. Nothing above 32: that is 1024 threads, the hardware
#     block ceiling.
#   B is NOT a tiling axis here. Upstream welds it to the hidden dimension --
#     `B = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))` (fused_linear_cross_entropy.py:425)
#     -- so it is derived from the test_config's D in bench(), exactly as upstream derives it.
#     Sweeping it independently would measure launches upstream cannot issue.
#   num_stages is absent: no loop in the kernel body, so the axis is dead.


def get_test_configs():
    """Problem sizes only (B7). N is the flat element count of the dx gradient,
    N = 4 * T * 4096 from x = randn(B * T, H) at
    benchmarks/modules/benchmark_cross_entropy.py:43 over the T sweep at
    benchmarks/modules/benchmark_cross_entropy.py:21, with B, H at
    benchmarks/modules/benchmark_cross_entropy.py:41. Full note in SHAPE_PROVENANCE."""
    return [
        {"N": 4194304, "D": 4096},
        {"N": 16777216, "D": 4096},
        {"N": 67108864, "D": 4096},
        {"N": 268435456, "D": 4096},
    ]


def get_tiling_configs():
    """B13: contain upstream's launched value, then step past both ends. One axis only -- see
    the TILING PROVENANCE block for why B belongs to the test_config and num_stages is dead."""
    return [{"num_warps": w} for w in (1, 2, 4, 8, 16, 32)]


# 原来源计时辅助函数内联保留，不由独立 CI 导入。
def _timing_stats(all_ms, warmup_ms, rep_ms):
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
        # 原 benchmark 的低采样标记，独立 CI 不消费这些结果。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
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
    """追加一条原来源 JSONL 记录并刷新。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config, tiling_config):
    """Build the inputs outside the closure (B23), then time one launch.

    B and the grid are DERIVED, not swept: upstream computes
    B = min(MAX_FUSED_SIZE, next_power_of_2(H)) (fused_linear_cross_entropy.py:425) and launches
    cdiv(N, B) programs (:427), so both follow from the test_config here.

    内核原地乘以 scalar；g=-1.0 保持绝对值，使重复调用不把缓冲区推向零、inf 或 denormal。
    不额外 clone 输入，不改变固定 MR 的测量范围。
    """
    N = test_config["N"]
    D = test_config["D"]
    num_warps = tiling_config["num_warps"]

    B = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))

    torch.manual_seed(0)
    x = torch.randn(N, device=DEVICE, dtype=DTYPE)
    g = torch.tensor(-1.0, device=DEVICE, dtype=torch.float32)

    grid = (triton.cdiv(N, B), )

    def run():
        elementwise_mul_kernel[grid](
            x=x,
            g=g,
            N=N,
            B=B,
            num_warps=num_warps,
        )

    return timed_run(run)


def make_record(test_config, tiling_config, result):
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tuple(sorted(test_config.items())), SHAPE_PROVENANCE)
    return {
        "test_config":
        {"params": dict(test_config), "source": "default", "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"params": dict(tiling_config), "source": "default"},
        **{
            k: result[k]
            for k in ("latency_us", "latency_p50_us", "latency_p90_us", "latency_std_us", "n_runs", "warmup_ms", "rep_ms") if k in result
        },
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

    units = select_work_units(build_work_units(get_test_configs(), get_tiling_configs()), args.begin, args.end)

    _name = (f"bench_result_{args.begin}_{args.end}.jsonl" if args.begin is not None else "bench_result.jsonl")
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)), _name)
    _fh = open(_out, "w") if args.json else None
    for tc, til in units:
        rec = make_record(tc, til, bench(tc, til))
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{tc} {til} "
                  f"p50={rec['latency_us']:>10.2f}us "
                  f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
