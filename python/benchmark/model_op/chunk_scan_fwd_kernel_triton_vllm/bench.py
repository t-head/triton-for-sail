# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/chunk_scan_fwd_kernel_triton_vllm/bench.py
# 许可：../licenses/Apache-2.0.txt；内部新增计时辅助另适用仓库根 MIT。
# 被调用 source 的 Mamba 适配版权、真实完整 LICENSE 与 AUTHORS 另见 source.py。
# 修改通知：补来源和许可，删除内部辅助/数据库说明与失效行号；
# 修正本地默认策略、合成输入及测量范围说明，保留原执行正文、参数和失败行为。
"""vLLM SSD Chunk Scan 的固定库存 benchmark，未验收为独立 CI 实例。

计时完整 chunk_scan_fwd wrapper，含 Python 检查、stride/meta/grid 准备与单 launch；
不是纯 kernel 时间。输入和 out 预分配在计时闭包外，kernel 不读 out，重复覆盖同一输出。
三组 workload ×32 组 tiling 共96单元；不启用 D、z 或 initial_states。
cb/states 为合成随机输入，dA_cumsum 也是随机值，不来自完整 SSD 前序流水线。
仅保留延迟字段，不新增 FLOP/byte 公式或声称完整模型端到端性能。
原 do_bench、舍入统计、最多一次补采及失败组合跳过不用于独立 CI 成功协议。
原循环不使用 finally 关闭文件；全部组合失败仍无显式失败退出，不把退出码当成功依据。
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
from source import chunk_scan_fwd

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "_chunk_scan_fwd_kernel"
ENTRYPOINT = "chunk_scan_fwd"
TRIGGER = "mode=default; wrapper path fixed by bench"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20


DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

# 固定 MR 的本地合成 workload，不声明生产数据或模型配置推导。
SHAPE_PROVENANCE = (
    "self_chosen",
    "固定 MR 的三组 workload 保留尺寸与顺序；non-production/synthetic；"
    "未据单文件对照断言固定公开提交全仓不存在同算子 benchmark/test。"
)
SHAPE_PROVENANCE_OVERRIDES = {}

# batch=1，seqlen 是 flattened token 数，chunk_size 决定 nchunks。
def get_test_configs() -> list:
    """保留原问题尺寸与顺序。"""
    return [
        {"batch": 1, "seqlen": 2048, "nheads": 128, "headdim": 64, "chunk_size": 256, "dstate": 128},
        {"batch": 1, "seqlen": 8192, "nheads": 128, "headdim": 64, "chunk_size": 256, "dstate": 128},
        {"batch": 1, "seqlen": 16384, "nheads": 128, "headdim": 64, "chunk_size": 256, "dstate": 128},
    ]


# 公开 vLLM 固定 source 使用 autotune Config 和 META grid；MR 移除 autotune。
# min(dim,64) 是本地 wrapper 默认，不是上游 fallback。保留本地 Cartesian 扫描，
# 仅其中部分配置对应公开 Config，不能将全部32组声称为上游原单元。
# 五个旋钮先进入 wrapper 再决定 launch；失败组合打印后跳过，不输出 error record。
def get_tiling_configs() -> list:
    """仅扫描 launch 参数，全部传入本地 wrapper。"""
    return [
        {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
         "num_warps": w, "num_stages": s}
        for bm in (32, 64)
        for bn in (32, 64)
        for bk in (32, 64)
        for w in (4, 8)
        for s in (2, 3)
    ]


def make_inputs(test_config: dict) -> dict:
    """分配原合成输入，不计时或 launch。"""
    batch, seqlen = test_config["batch"], test_config["seqlen"]
    nheads, headdim = test_config["nheads"], test_config["headdim"]
    chunk_size, dstate = test_config["chunk_size"], test_config["dstate"]
    # Implicit constraints of the vLLM flattened chunk-scan layout.
    if batch != 1:
        raise ValueError(f"vllm chunk_scan uses a flattened layout; batch must be 1, got {batch}")
    if seqlen % chunk_size != 0:
        raise ValueError(f"seqlen ({seqlen}) must be a multiple of chunk_size ({chunk_size})")
    # 固定本地输入 ngroups=8，不扫描；不据未读模型文件声称生产配置归属。
    ngroups = 8
    nchunks = seqlen // chunk_size
    torch.manual_seed(0)
    return {
        "x": torch.randn(seqlen, nheads, headdim, device=DEVICE, dtype=DTYPE),
        "C": torch.randn(seqlen, ngroups, dstate, device=DEVICE, dtype=DTYPE),
        "cb": torch.randn(nchunks, ngroups, chunk_size, chunk_size, device=DEVICE, dtype=DTYPE),
        "dt": torch.rand(nheads, nchunks, chunk_size, device=DEVICE, dtype=torch.float32) * 0.1,
        "dA_cumsum": torch.randn(nheads, nchunks, chunk_size, device=DEVICE,
                                 dtype=torch.float32) * 0.1,
        "states": torch.randn(nchunks, nheads, headdim, dstate, device=DEVICE,
                              dtype=torch.float32),
        "seq_idx": torch.zeros(nchunks, device=DEVICE, dtype=torch.int64),
        "cu_chunk_seqlens": torch.arange(0, seqlen + 1, chunk_size, device=DEVICE,
                                         dtype=torch.int32),
        "out": torch.empty(seqlen, nheads, headdim, device=DEVICE, dtype=torch.float32),
    }


# 保留固定 MR 内联的库存计时和连续切片正文；独立 CI 不调用此 timer。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """保留原微秒舍入统计。"""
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
    """保留原最多一次补采预算；rep 为毫秒而不是重复次数。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留原 do_bench 及最多一次独立补采，不用于固定 CI Event 协议。"""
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
        # 仅保留库存低样本标记，不替代独立 CI 的样本数验收。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """保留原先 workload 后 tiling 的展开顺序。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """保留连续切片及参数拒绝行为。"""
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
    """追加一条 JSONL 并 flush，保留原行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()



def bench(test_config: dict, tiling_config: dict) -> dict:
    """先准备输入，再计时完整 wrapper（一个 Triton launch）。"""
    inputs = make_inputs(test_config)
    bm, bn = tiling_config["BLOCK_SIZE_M"], tiling_config["BLOCK_SIZE_N"]
    bk = tiling_config["BLOCK_SIZE_K"]
    nw, ns = tiling_config["num_warps"], tiling_config["num_stages"]

    def run():
        chunk_scan_fwd(
            inputs["cb"], inputs["x"], inputs["dt"], inputs["dA_cumsum"],
            inputs["C"], inputs["states"], inputs["cu_chunk_seqlens"],
            inputs["out"], inputs["seq_idx"],
            BLOCK_SIZE_M_OVERRIDE=bm,
            BLOCK_SIZE_N_OVERRIDE=bn,
            BLOCK_SIZE_K_OVERRIDE=bk,
            num_warps=nw, num_stages=ns,
        )

    stats = timed_run(run)
    return {**stats, "data_type": DTYPE_NAME[DTYPE]}


def make_record(test_config, tiling_config, result=None, error=None):
    """保留原记录组装；main 的组合异常路径跳过，不发 error record。"""
    tc_name = ("b{batch}_s{seqlen}_h{nheads}_hd{headdim}"
               "_cs{chunk_size}_ds{dstate}").format(**test_config)
    tier, ref = SHAPE_PROVENANCE_OVERRIDES.get(tc_name, SHAPE_PROVENANCE)
    rec = {
        "test_config": {"name": tc_name, "params": dict(test_config), "source": "default",
                        "provenance_tier": tier, "provenance_ref": ref},
        "tiling_config": {
            "name": ("BM{BLOCK_SIZE_M}_BN{BLOCK_SIZE_N}_BK{BLOCK_SIZE_K}"
                     "_w{num_warps}_s{num_stages}").format(**tiling_config),
            "params": dict(tiling_config), "source": "default"},
    }
    if error is not None:
        rec["error"] = str(error)[:200]
        return rec
    rec.update(result)
    rec["tested_at"] = datetime.now(timezone.utc).isoformat()
    rec["kernel_name"] = TARGET_KERNEL
    rec["entrypoint"] = ENTRYPOINT
    rec["trigger"] = {"description": TRIGGER}
    rec["launched_kernels"] = LAUNCHED_KERNELS
    return rec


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
            rec = make_record(tc, til, result=bench(tc, til))
        except Exception as e:
            print(f"DROPPED_UNIT\t{tc}\t{til}\t{e!r}", file=sys.stderr)
            continue
        if _fh is not None:
            emit_record(_fh, rec)
        if not args.json:
            label = f"{rec['test_config']['name']:<44} {rec['tiling_config']['name']:<34}"
            if "error" in rec:
                print(f"{label} FAILED: {rec['error']}")
            else:
                print(f"{label} p50={rec['latency_p50_us']:>9.2f}us  "
                      f"p90={rec['latency_p90_us']:>9.2f}us  n={rec['n_runs']}")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
