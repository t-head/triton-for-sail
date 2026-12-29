# SPDX-License-Identifier: MIT
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/masked_compaction_triton_triton_kernels/bench.py
# 内部新增基准与计时辅助已获公开授权，适用仓库根 MIT LICENSE。
# 被调用内核的 Triton MIT 版权及全文另见 source.py 与 ../licenses/Triton-Tutorial-MIT.txt。
# 修改通知：保留执行正文及 workload 数值；修正来源标签、测量说明，删除内部历史引用。
"""Masked Compaction 单内核直接 launch 的 latency 基准；不是完整 wrapper 时间。

四 workload ×六 warps 为24静态单元，未证明所有调度合法或运行时长。
计时使用原 do_bench，保留最多一次补采、舍入统计、失败跳过和原退出行为，
不用于独立 CI 的正确性、成功或完整性协议；收录不表示已执行或 CI 验收。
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
from source import _masked_compaction  # noqa: E402

TARGET_KERNEL = "_masked_compaction"
ENTRYPOINT = "_masked_compaction"
TRIGGER = "直接启动 _masked_compaction，绕过 compaction wrapper；输入、两个输出及 grid 在闭包外准备，闭包内仍求值 bitmask stride；二维 int32 bitmask、sentinel=-1、K=4，重复覆盖同一输出，不是完整 MoE 或 wrapper 时间"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4

# 唯一浮点张量 yv 为 fp32；indices 和 bitmask 为 int32。
DTYPE = torch.float32
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = ("self_chosen", ("保留固定 MR 本地选择的 B=8192/16384/31744、K=4、n_words=4。公开对照 "
                                    "triton-lang/triton@a1afb13b3be67593717bad636d18d5ac70ecd857 的 "
                                    "python/triton_kernels/bench/bench_mlp.py 保留128专家/4 active专家，"
                                    "但 batch_per_expt 仅1/2/4/8/16/32/64，global batch 为32至2048，"
                                    "公开各 rank 的输入行数还除以 n_ranks；不支持原前三项是该固定对照的前三大 token 数。"
                                    "未证实历史 ladder 的固定提交，不声明完整上游 workload 或性能复现"))
SHAPE_PROVENANCE_OVERRIDES = {
    "B8192_K4_nw2":
    ("upstream_test", ("仅 shape 参数参考 triton-lang/triton@a1afb13b3be67593717bad636d18d5ac70ecd857 "
                       "的 python/triton_kernels/tests/test_compaction.py：(n_tokens,n_cols,k)=(8192,64,4)，"
                       "对应 B=8192/K=4/n_words=2。公开 values 为 bf16、按 keep 概率构造 mask，"
                       "本地 values 为 fp32、直接随机 int32 bitmask；不声明完整输入或性能复现")),
}


def get_test_configs():
    """保留固定四组数值；前三项本地选择，第四项只参考公开 test shape。"""
    return [
        {"B": 8192, "K": 4, "n_words": 4},
        {"B": 16384, "K": 4, "n_words": 4},
        {"B": 31744, "K": 4, "n_words": 4},
        {"B": 8192, "K": 4, "n_words": 2},
    ]


def get_tiling_configs():
    """本地 warps sweep；公开 wrapper 未显式传 warps，不保证本地全部组合合法。"""
    return [{"num_warps": w} for w in (1, 2, 4, 8, 16, 32)]


# 保留原计时和连续分片辅助，不使用它们判定独立 CI 成功。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """毫秒样本转微秒 p50/p90 和样本标准差，保留两位舍入。"""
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
    """rep 为毫秒预算；首组不足时按最慢样本选择至多一次补采预算。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """首组足量保留，否则至多一次补采并替换首组；需要真实设备。

    MAX_REP_PASSES 不形成四次循环；保留原不足采样时的局部标记。
    """
    import torch
    from triton.testing import do_bench  # 仅真实设备计时路径导入。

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
        # 仅局部标记；原 make_record 字段列表不输出它。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """保留原 workload 在外、tiling 在内的连续分片顺序。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """连续 [begin,end) 切片；两端必须同时指定。"""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """逐条写入 JSONL 并 flush，保留原输出行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config, tiling_config):
    """准备输入和输出后，计时直接 launch；原 rep=400ms。"""
    B = test_config["B"]
    K = test_config["K"]
    n_words = test_config["n_words"]
    num_warps = tiling_config["num_warps"]

    n_expts = 32 * n_words

    torch.manual_seed(0)
    yv = torch.randn((B, K), dtype=DTYPE, device=DEVICE)
    yi = torch.rand((B, n_expts), device=DEVICE).argsort(dim=-1)[:, :K].contiguous().to(torch.int32)
    bitmask = torch.randint(0, 2**31 - 1, (B, n_words), dtype=torch.int32, device=DEVICE)
    ret_yv = torch.empty_like(yv)
    ret_yi = torch.empty_like(yi)

    grid = (B, )

    def run():
        _masked_compaction[grid](
            yv,
            yi,
            bitmask,
            bitmask.stride(0),
            bitmask.stride(1),
            ret_yv,
            ret_yi,
            -1,  # 保留原 sentinel。
            K=K,
            num_warps=num_warps,
        )

    return timed_run(run, rep=400)


def make_record(test_config, tiling_config, result):
    """保留原记录字段；来源说明不代表执行或完整性验收。"""
    tc_name = "B{B}_K{K}_nw{n_words}".format(**test_config)
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    return {
        "test_config": {
            "name": tc_name, "params": dict(test_config), "source": "default", "provenance_tier": tier,
            "provenance_ref": ref
        },
        "tiling_config":
        {"name": "w{num_warps}".format(**tiling_config), "params": dict(tiling_config), "source": "default"},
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
        try:
            rec = make_record(tc, til, bench(tc, til))
        except Exception as exc:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
            continue
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{rec['test_config']['name']:<20} "
                  f"{rec['tiling_config']['name']:<8} "
                  f"p50={rec['latency_us']:>10.2f}us "
                  f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
