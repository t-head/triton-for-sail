# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# FLA 选块逻辑另适用 MIT；公开贡献者：https://github.com/fla-org/flash-linear-attention/graphs/contributors
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/parallel_nsa_fwd_kernel_triton_fla/bench.py
# 固定公开对照：fla-org/flash-linear-attention @ 15bab370c7bf372feee445a81dc30f9ca7454786
# 对照路径：benchmarks/ops/registry.py、tests/ops/test_nsa.py、fla/ops/nsa/parallel.py。
# 原 Apache SPDX 保留，全文见 ../licenses/Apache-2.0.txt；FLA 部分的 MIT 见 ../licenses/flash-linear-attention-MIT.txt。
# 内部新增计时辅助已获公开授权，新增部分另适用 ../../../../LICENSE；不把 FLA 版权归给根许可作者。
# 修改通知：补固定来源与具体许可归属，删除内部辅助引用、历史观测和失效行号，中文化说明。
# 保留原 workload、tiling、输入、计时、补采、记录、分片和失败/退出行为；未执行测试，未验收为 CI 实例。
# 本地 lint 兼容修改：仅拆分两处分号语句，保持配置生成和集合/列表更新顺序。
"""NSA 选块 attention forward 的直接 launch 基准，不是完整 NSA 或公开 wrapper 时间。

定长 TQ == TK、IS_VARLEN=False，三组序列元数据为 None；USE_BLOCK_COUNTS=False，
block_counts 实参为整数 S_eff，grid=(TQ, NV, B*H)。输入、选块、输出、lse 和 grid 在闭包外，
计时仅调用一个 kernel，重复覆盖同一 o/lse；BV 分区重复写 lse 不构成无竞争或逐位一致证明。

选块复用公开 registry 的 causal random top-S：无效项填 -1 后排序，kernel 跳过负 block ID。
仅报告 latency，不按 shape 推断真实稀疏 FLOPS；原 do_bench 和退出码不用于独立 CI 成功协议。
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
from source import parallel_nsa_fwd_kernel

TARGET_KERNEL = "parallel_nsa_fwd_kernel"
ENTRYPOINT = "parallel_nsa_fwd_kernel"
TRIGGER = "定长 TQ==TK 的直接单 kernel launch；IS_VARLEN=False、三组序列元数据为 None、USE_BLOCK_COUNTS=False、block_counts 为整数 S_eff、grid=(TQ,NV,B*H)；准备在计时闭包外，不是完整 NSA 或公开 wrapper"
LAUNCHED_KERNELS = [TARGET_KERNEL]

# 64 tiling ×3 shape=192 单元为静态推导；保留原分片大小，不保证分片隔离或设备合法性。
BENCH_SHARD_SIZE = 8
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.bfloat16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 只对照 shape 参数，不声明完整公开输入、dispatch、计时或历史提取 SHA 一致。
SHAPE_PROVENANCE = (
    "upstream_bench",
    "fla-org/flash-linear-attention @ 15bab370c7bf372feee445a81dc30f9ca7454786: "
    "benchmarks/ops/registry.py 的 _nsa_shapes 参数参考，K=V=D；本地 bf16、seed=0、输入乘0.3，直接 launch"
)
SHAPE_PROVENANCE_OVERRIDES = {
    tuple(sorted({"B": 4, "H": 2, "HQ": 32, "K": 64, "V": 64, "S": 16, "T": 2048, "BS": 32}.items())): (
        "upstream_test",
        "fla-org/flash-linear-attention @ 15bab370c7bf372feee445a81dc30f9ca7454786: "
        "tests/ops/test_nsa.py 的 test_parallel shape 参数 (4,2048,2,32,64,16,32)，K=V=D；"
        "公开该项为 fp16、scale=0.1、seed=42，本地为 bf16、scale=K**-0.5、seed=0、输入乘0.3，不是完整复现"
    ),
}


# 前两项对应 registry 的两个 shape；第三项只取公开 test 的 shape 参数。
def get_test_configs():
    """仅 workload 参数；BS 改变 block ID 对应的 token 分区，不是自由 tiling 轴。"""
    return [
        {"B": 1, "H": 1, "HQ": 32, "K": 128, "V": 128, "S": 16, "T": 8192, "BS": 64},
        {"B": 1, "H": 1, "HQ": 64, "K": 256, "V": 256, "S": 16, "T": 32768, "BS": 64},
        {"B": 4, "H": 2, "HQ": 32, "K": 64, "V": 64, "S": 16, "T": 2048, "BS": 32},
    ]


# BV 是本地 sweep；公开 wrapper 按 shared-memory 分支选 cap=128/256，不扫描整个 BV 集合。
# warps=1/2/4/8 和 stages=1/2/3 对应公开 autotune 范围；四项 anchor 扩展是本地追加。
# BK 固定 min(256,next_power_of_2(K))，覆盖本地三组 K；不复现公开设备分支或保证任意 K。
def get_tiling_configs():
    """60 项 cross product 加4项 anchor 扩展；不是全部公开默认 dispatch。"""
    up_bv, up_w, up_s = (16, 32, 64, 128, 256), (1, 2, 4, 8), (1, 2, 3)
    cfgs = [{"BV": bv, "num_warps": w, "num_stages": s}
            for bv in up_bv for w in up_w for s in up_s]
    seen = {tuple(sorted(c.items())) for c in cfgs}
    anchor = {"BV": 128, "num_warps": 4, "num_stages": 2}
    for axis, values in (("BV", (8, 512)), ("num_warps", (16,)), ("num_stages", (4,))):
        for v in values:
            cand = dict(anchor)
            cand[axis] = v
            key = tuple(sorted(cand.items()))
            if key not in seen:
                seen.add(key)
                cfgs.append(cand)
    return cfgs


def _timing_stats(all_ms, warmup_ms, rep_ms):
    """毫秒样本转微秒；保留原舍入统计，不用于独立 CI 协议。"""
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
    """rep 是毫秒预算，不是次数；首组不足时按已有样本选择一次后续预算。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留原 do_bench；首组足量则保留，否则最多补采一次并替换首组。"""
    import torch
    from triton.testing import do_bench  # 仅真实设备计时才需要。

    def _sample(rep_ms):
        for _ in range(prewarm):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms = do_bench(fn, warmup=warmup, rep=rep_ms, return_mode="all")
        if hasattr(times_ms, "tolist"):  # 部分 Triton 版本返回 tensor。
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
        # 保留局部标记；原 make_record 字段列表不输出它。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """按 shape 外层、tiling 内层顺序展开；保留原分片轴。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """连续 [begin,end) 切片；本文件不决定切分边界。"""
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
    """逐条写入 JSONL 并 flush；保留原行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()



def bench(test_config, tiling_config):
    """闭包外构造输入/选块/输出，闭包内直接 launch 一次。"""
    B, H, HQ = test_config["B"], test_config["H"], test_config["HQ"]
    K, V, S, T, BS = (test_config["K"], test_config["V"], test_config["S"],
                      test_config["T"], test_config["BS"])
    BV = tiling_config["BV"]
    num_warps, num_stages = tiling_config["num_warps"], tiling_config["num_stages"]
    G = HQ // H
    scale = K ** -0.5
    BK = min(256, triton.next_power_of_2(K))   # 固定 MR 策略，不执行公开设备 cap 分支。
    NV = triton.cdiv(V, BV)

    torch.manual_seed(0)
    q = torch.randn(B, T, HQ, K, device=DEVICE, dtype=DTYPE) * 0.3
    k = torch.randn(B, T, H, K, device=DEVICE, dtype=DTYPE) * 0.3
    v = torch.randn(B, T, H, V, device=DEVICE, dtype=DTYPE) * 0.3

    # 复用 FLA registry 的 causal random top-S，-1 填充后排序；原整数/连续化行为保留。
    NB = triton.cdiv(T, BS)
    valid = (torch.arange(NB, device=DEVICE)[None, None, None, :]
             <= (torch.arange(T, device=DEVICE) // BS)[None, :, None, None])
    scores = torch.rand(B, T, H, NB, device=DEVICE).masked_fill(~valid, float("-inf"))
    topv, topi = scores.topk(min(S, NB), dim=-1)
    block_indices = (topi.masked_fill(topv == float("-inf"), -1)
                     .sort(-1)[0].to(torch.long).contiguous())
    S_eff = block_indices.shape[-1]
    o = torch.zeros(B, T, HQ, V, device=DEVICE, dtype=DTYPE)
    lse = torch.zeros(B, T, HQ, device=DEVICE, dtype=torch.float32)
    grid = (T, NV, B * H)

    def run():
        parallel_nsa_fwd_kernel[grid](
            q, k, v, o, lse, scale, block_indices, S_eff,
            None, None, None, T, T,
            H=H, HQ=HQ, G=G, K=K, V=V, S=S_eff, BS=BS, BK=BK, BV=BV,
            IS_VARLEN=False, USE_BLOCK_COUNTS=False,
            num_warps=num_warps, num_stages=num_stages)

    return timed_run(run)


def make_record(test_config, tiling_config, result):
    """分片和非分片路径共用记录构造，保留原字段及 metadata。"""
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
