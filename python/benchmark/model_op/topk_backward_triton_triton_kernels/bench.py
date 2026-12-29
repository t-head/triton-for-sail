# SPDX-License-Identifier: Apache-2.0
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/topk_backward_triton_triton_kernels/bench.py
# 保留原 Apache SPDX，全文见 ../licenses/Apache-2.0.txt。
# 索引选择适配对照公开 topk_torch；该部分另保留 Triton MIT 归属：
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# MIT 全文见 ../licenses/Triton-Tutorial-MIT.txt，不将其改标 Apache。
# 内部新增计时/基准辅助已获公开授权，新增部分另适用仓库根 MIT。
# 修改通知：保留执行正文；修正 TRIGGER/provenance，删除内部历史引用和失效行号。
"""Top-K backward 直接单内核 launch 基准，不含 wrapper 输出分配。

五 workload ×六 warps 为30静态单元，不证明所有调度合法。保留原 do_bench、
至多一次补采、舍入统计和异常直接传播，关闭文件无 finally；原 timer 和退出
行为不用于独立 CI 的成功/完整性协议，收录不表示已经运行或 CI 验收。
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
from source import _topk_backward  # noqa: E402

TARGET_KERNEL = "_topk_backward"
ENTRYPOINT = "_topk_backward"
TRIGGER = "直接启动 _topk_backward，绕过 topk_backward wrapper；输入、dx、N_EXPTS_PAD 和 grid 在闭包外，闭包内仍求值 stride 和 tiling 参数；APPLY_SOFTMAX=True、NRows=None，stable argsort 截取的每行 indices 唯一，重复覆盖 dx；不是完整 wrapper、forward 或 MoE 时间"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.bfloat16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

DEVICE = triton.runtime.driver.active.get_active_torch_device()

SHAPE_PROVENANCE = ("self_chosen", ("保留固定 MR 的五个本地合成 workload，不用历史 wheel、记录或说明文件证明来源。"
                                    "索引构造参考 triton-lang/triton@a1afb13b3be67593717bad636d18d5ac70ecd857 的 "
                                    "python/triton_kernels/triton_kernels/topk.py 中 topk_torch 的 stable argsort 选择；"
                                    "这不是 workload 数值、完整 forward 或模型性能复现的证据"))
SHAPE_PROVENANCE_OVERRIDES = {}


# k 直接作为 N_EXPTS_ACT，固定为2的幂；每 program 一行，全部启用 softmax。
def get_test_configs():
    return [
        {"n_rows": 1024, "n_expts": 128, "k": 4, "apply_softmax": True},
        {"n_rows": 4096, "n_expts": 128, "k": 8, "apply_softmax": True},
        {"n_rows": 4096, "n_expts": 256, "k": 8, "apply_softmax": True},
        {"n_rows": 8192, "n_expts": 128, "k": 8, "apply_softmax": True},
        {"n_rows": 16384, "n_expts": 256, "k": 8, "apply_softmax": True},
    ]


# N_EXPTS_PAD 按专家数取整，不扫描；warps 为本地 sweep，stages 未覆盖。
# 固定公开 wrapper 未显式传 warps；原内核没有循环，不保证全部本地调度合法。
def get_tiling_configs():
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


def make_inputs(test_config):
    """一次构造 x、每行唯一的 int16 indices、dy_vals 与 dx。

    stable argsort 是每行排列，截取不重复；原 scatter 不执行去重，
    不能据此保证任意 indices 输入无竞争。
    """
    n_rows = test_config["n_rows"]
    n_expts = test_config["n_expts"]
    k = test_config["k"]
    torch.manual_seed(0)
    x = torch.randn((n_rows, n_expts), dtype=torch.float32, device=DEVICE).to(DTYPE)
    y_indx = torch.argsort(-x.float(), dim=1, stable=True)[:, :k].contiguous().to(torch.int16)
    dy_vals = torch.randn((n_rows, k), dtype=torch.float32, device=DEVICE).to(DTYPE)
    dx = torch.empty_like(x)
    return {"x": x, "y_indx": y_indx, "dy_vals": dy_vals, "dx": dx, "n_rows": n_rows, "n_expts": n_expts, "k": k}


def bench(test_config, tiling_config):
    """闭包外准备输入、dx、padding 和 grid；计时一次 launch，rep=400ms。"""
    inp = make_inputs(test_config)
    x, y_indx, dy_vals, dx = inp["x"], inp["y_indx"], inp["dy_vals"], inp["dx"]
    n_rows, n_expts, k = inp["n_rows"], inp["n_expts"], inp["k"]
    apply_softmax = test_config["apply_softmax"]
    # 由专家数推导，不扫描 active k padding。
    N_EXPTS_PAD = triton.next_power_of_2(n_expts)
    grid = (n_rows, )

    def run():
        _topk_backward[grid](
            y_indx,
            y_indx.stride(0),
            dy_vals,
            dy_vals.stride(0),
            x,
            x.stride(0),
            dx,
            dx.stride(0),
            n_rows,
            None,  # NRows：保留本地 wrapper 的固定值。
            n_expts,
            APPLY_SOFTMAX=apply_softmax,
            N_EXPTS_ACT=k,
            N_EXPTS_PAD=N_EXPTS_PAD,
            num_warps=tiling_config["num_warps"],
        )

    return timed_run(run, rep=400)


def make_record(test_config, tiling_config, result):
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tuple(sorted(test_config.items())), SHAPE_PROVENANCE)
    return {
        "test_config": {"params": test_config, "source": "default", "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {"params": tiling_config, "source": "default"},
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
        rec = make_record(tc, til, bench(tc, til))
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            print(f"{rec['test_config']['params']} {rec['tiling_config']['params']} p50={rec['latency_us']:>10.2f}us")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
