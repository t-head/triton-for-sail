# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/kernel_paged_attention_2d_triton_vllm/bench.py
# 完整 Apache-2.0 许可见 ../licenses/Apache-2.0.txt；内部新增计时辅助已获公开授权，另适用根 MIT。
# 被调用 source 的四位公开作者与固定公开对照另见 source.py，不改变其归属。
# 修改通知：增加固定来源、许可和真实测量范围，修正失效行号、未证实的模型归属及安全保证，
# 删除内部辅助/数据库说明、历史测量观测和失效引用；保留固定 MR 执行正文、四 workload 和30 tiling。
# 计时完整 decode-only wrapper，含参数/stride/grid、block_table.to(int32) 与一次 launch；
# 本例 block_table 已为 int32，转换通常不复制；query/cache/table/seq_lens/output 在闭包外分配。
# 重复覆盖同一 output，kernel 不读取 output；不含 prefill、KV cache 写入、调度或模型端到端性能。
# 原 do_bench、rep=400ms、一次补采、舍入统计、局部 low_sample、切片和失败跳过行为保留；
# 原记录字段列表不输出 low_sample，文件关闭无 finally，全部失败仍无显式失败退出。
# 原 timer/退出码不用于独立 CI 成功协议；未执行测试或验收为 CI 实例。
"""Paged Attention 固定 MR benchmark，完整本地 decode wrapper 时间。"""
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
from source import paged_decode_attention   # noqa: E402

TARGET_KERNEL = "kernel_paged_attention_2d"
ENTRYPOINT = "paged_decode_attention"
TRIGGER = (
    "完整 paged_decode_attention decode-only wrapper，含参数/stride/grid 准备、"
    "block_table.to(int32) 和一次 grid=(num_seqs,num_kv_heads) launch；"
    "本例表已为 int32，所有输入和 output 预分配在闭包外。"
    "USE_ALIBI_SLOPES=False、USE_SINKS=False、SLIDING_WINDOW=0、"
    "filter_by_query_len=False、USE_FP8=False（输出缩放分支）；"
    "KV cache 为 fp16，也不进入 FP8 KV 反量化；不是完整 serving 或模型端到端性能。"
)
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.float16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 保留 self_chosen；没有将本地合成输入升级为经证实的生产模型或上游 benchmark 配置。
SHAPE_PROVENANCE = ("self_chosen", (
    "固定 MR 的四组合成 decode 输入：GQA 32/8 D128 和 MHA 32/32 D64，"
    "page_size=16/32；仅两个2的幂 page 分支，不覆盖非2的幂物理块。"
    "公开 source 对照为 vllm-project/vllm@51a99565c398c8320de8131e07731c75c52eb87c: "
    "vllm/v1/attention/ops/chunked_prefill_paged_decode.py；"
    "该 source 不能单独证明生产模型或全仓 benchmark 归属。"
    "本地 seq_len 均可被256整除，表和物理 cache 另留一最大 tile 的容量；"
    "这不是任意尾部、映射或调度均安全的证明。"
))
SHAPE_PROVENANCE_OVERRIDES = {}


# batch/seq_len 是 workload；两类 head 配置形成不同 constexpr，page_size=16/32。
def get_test_configs():
    return [
        {"batch": 16, "seq_len": 512, "head_dim": 128,
         "num_heads": 32, "num_kv_heads": 8, "page_size": 16},
        {"batch": 16, "seq_len": 4096, "head_dim": 128,
         "num_heads": 32, "num_kv_heads": 8, "page_size": 16},
        {"batch": 128, "seq_len": 4096, "head_dim": 128,
         "num_heads": 32, "num_kv_heads": 8, "page_size": 16},
        {"batch": 32, "seq_len": 2048, "head_dim": 64,
         "num_heads": 32, "num_kv_heads": 32, "page_size": 32},
    ]


# BLOCK_SIZE 是 MR override 的逻辑 tile，256 超出公开 wrapper 的128 cap；
# 保留原 warps=1/2/4/8/16/32，不保证所有组合合法；num_stages 未传入或扫描。
def get_tiling_configs():
    return [
        {"BLOCK_SIZE": bs, "num_warps": w}
        for bs in (16, 32, 64, 128, 256)
        for w in (1, 2, 4, 8, 16, 32)
    ]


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
    """首组样本不足时选择至多一次补采预算；rep 单位为毫秒而非次数。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留原 do_bench：首组足量则保留，否则按较大 rep 至多重新采样一次。"""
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
        # 保留原局部标记；make_record 不输出此字段。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """连续 [begin,end) 切片；本 benchmark 不自行决定切分。"""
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
    """逐条写入 JSONL 并 flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()



def make_inputs(test_config):
    """闭包外准备 paged cache，表和物理 cache 另留一最大 tile 的容量。"""
    num_seqs = test_config["batch"]
    seq_len = test_config["seq_len"]
    head_size = test_config["head_dim"]
    num_query_heads = test_config["num_heads"]
    num_kv_heads = test_config["num_kv_heads"]
    page_size = test_config["page_size"]

    x = 16 // (torch.finfo(DTYPE).bits // 8)      # K-cache 向量宽度，本例 fp16 为8
    pages_per_seq = triton.cdiv(seq_len, page_size)
    table_cols = pages_per_seq + triton.cdiv(256, page_size)
    total_pages = num_seqs * table_cols

    torch.manual_seed(0)
    key_cache = torch.randn(total_pages, num_kv_heads, head_size // x, page_size, x,
                            device=DEVICE, dtype=DTYPE)
    value_cache = torch.randn(total_pages, num_kv_heads, head_size, page_size,
                              device=DEVICE, dtype=DTYPE)
    block_table = torch.arange(total_pages, device=DEVICE,
                               dtype=torch.int32).view(num_seqs, table_cols)
    query = torch.randn(num_seqs, num_query_heads, head_size, device=DEVICE, dtype=DTYPE)
    seq_lens = torch.full((num_seqs,), seq_len, device=DEVICE, dtype=torch.int32)
    output = torch.empty(num_seqs, num_query_heads, head_size, device=DEVICE, dtype=DTYPE)
    sm_scale = 1.0 / (head_size ** 0.5)
    return {"query": query, "output": output, "key_cache": key_cache,
            "value_cache": value_cache, "block_table": block_table, "seq_lens": seq_lens,
            "num_kv_heads": num_kv_heads, "sm_scale": sm_scale}


def bench(test_config, tiling_config):
    """唯一计时实现：完整本地 wrapper，输入和 output 分配在闭包外。"""
    inputs = make_inputs(test_config)
    num_warps = tiling_config["num_warps"]
    BLOCK_SIZE = tiling_config["BLOCK_SIZE"]

    def run():
        paged_decode_attention(
            query=inputs["query"],
            output=inputs["output"],
            key_cache=inputs["key_cache"],
            value_cache=inputs["value_cache"],
            block_table=inputs["block_table"],
            seq_lens=inputs["seq_lens"],
            num_kv_heads=inputs["num_kv_heads"],
            sm_scale=inputs["sm_scale"],
            alibi_slopes=None,
            sliding_window=0,
            kv_cache_dtype="auto",
            output_scale=None,
            query_start_loc=None,
            sinks=None,
            num_warps=num_warps,
            BLOCK_SIZE_OVERRIDE=BLOCK_SIZE,
        )

    # 保留原400ms预算，不用历史设备样本数当本次测量证据。
    return timed_run(run, rep=400)


def make_record(test_config, tiling_config, result):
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
            print(f"{tc} {til} p50={rec['latency_us']:>10.2f}us "
                  f"std={rec['latency_std_us']:>8.2f}us n={rec['n_runs']}")

    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
