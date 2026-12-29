# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm/bench.py
# 保留原 Apache SPDX，全文见 ../licenses/Apache-2.0.txt；内部新增计时辅助已获公开授权，另适用仓库根 MIT。
# 被调用 source 的 FLA MIT 复制归属另见 source.py，不将该代码改标 Apache。
# 修改通知：增加固定来源、许可和完整 wrapper 范围，删除内部辅助/数据库说明及失效引用。
# 保留固定 MR 参数、输入、计时、切片、JSONL flush、失败跳过和原 finally 关闭文件行为。
# 原 do_bench/舍入统计及退出码不用于独立 CI 成功协议；全部组合失败仍无显式失败退出。
"""vLLM/FLA recurrent Gated Delta 的固定 MR 合成 benchmark，未验收为 CI 实例。"""
import argparse
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, os.path.dirname(__file__))
from source import fused_recurrent_gated_delta_rule_fwd  # noqa: E402

TARGET_KERNEL = "fused_recurrent_gated_delta_rule_fwd_kernel"
ENTRYPOINT = "fused_recurrent_gated_delta_rule_fwd"
TRIGGER = ("完整 fused_recurrent_gated_delta_rule_fwd wrapper，含输出及非原地逐 token state 分配、"
           "stride/meta/grid 准备和一次 grid=(NK=1,NV,N*HV) launch；每 program 串行循环 T。"
           "cu_seqlens=None、ssm_state_indices=None、num_accepted_tokens=None、"
           "inplace_final_state=False、use_qk_l2norm_in_kernel=False；"
           "不是 vLLM varlen/paged/speculative serving、packed decode 或模型端到端性能。")
LAUNCHED_KERNELS = [TARGET_KERNEL]

# 保留 MR 默认不分片；仅提供原有连续切片参数，不收录外部续跑控制。
BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.bfloat16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
DATA_TYPE = DTYPE_NAME[DTYPE]

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 保留 self_chosen 和四组输入，只将公开配置作为部分参数参考，不声称全仓无同算子 benchmark。
# 固定公开 Qwen3-Next 默认 K=V=128、key heads=16、value heads=32；本地 HV=H，
# 首项 HV=16，因此不是完整默认模型头配置。SchedulerConfig 的 128 为类内默认，实际可由 EngineArgs 覆盖。
# GDN metadata 普通 decode 阈值为 1，speculative 宽度取决于 num_spec+1；T=4/16 只是合成短序列。
# 上述三文件在 vLLM 固定对照 51a99565c398c8320de8131e07731c75c52eb87c 完整读取，
# 不据此确认全部服务 dispatch，也不把参数参考当作生产 workload 或实际运行证据。
SHAPE_PROVENANCE = (
    "self_chosen",
    "vllm-project/vllm@51a99565c398c8320de8131e07731c75c52eb87c: "
    "vllm/transformers_utils/configs/qwen3_next.py + vllm/config/scheduler.py + "
    "vllm/v1/attention/backends/gdn_attn.py；仅部分参数参考，本地 HV=H 与默认 value heads 不同",
)
SHAPE_PROVENANCE_OVERRIDES = {}


def get_test_configs():
    # 四个固定 MR 合成 workload，HV 在 make_inputs 中固定为 H；不扩大模型或 serving 归属。
    return [
        {"B": 128, "H": 16, "K": 128, "T": 1, "V": 128},
        {"B": 64, "H": 8, "K": 128, "T": 1, "V": 128},
        {"B": 64, "H": 8, "K": 128, "T": 4, "V": 128},
        {"B": 32, "H": 8, "K": 64, "T": 16, "V": 64},
    ]


def get_tiling_configs():
    # 保留 BV×warps×stages 的 80 组交叉，四 workload 共 320 单元。
    # 公开选定 launch 的默认为 BV=min(next_power_of_2(V),32)、warps=1、stages=3，
    # 扫描不等于全部来自公开 Config。BK 固定 next_power_of_2(K)，NK==1；不扫描 BK。
    # 原 mask/grid 的静态覆盖不保证任意调度组合可编译、可执行或性能稳定。
    return [{"BV": bv, "num_warps": w, "num_stages": s}
            for bv in (8, 16, 32, 64, 128)
            for w in (1, 2, 4, 8)
            for s in (1, 2, 3, 4)]


# 保留固定 MR 内联计时及切片辅助正文；MAX_REP_PASSES 不表示实际补采四次。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """逐次毫秒样本转换为原记录中的舍入微秒统计。"""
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
    """根据首组样本选择至多一次补采的毫秒预算，不是重复次数。"""
    if len(times_ms) >= min_runs or not times_ms:
        return rep_used
    need = max(
        math.ceil(rep_used * min_runs / len(times_ms) * 1.2),
        math.ceil(max(float(sample) for sample in times_ms) * min_runs * 1.2),
    )
    return need if need > rep_used else rep_used


def timed_run(fn, warmup=25, rep=100, prewarm=5, min_runs=MIN_RUNS):
    """保留原 do_bench：首组足量则保留，否则按一次更大的 rep 重新采样。"""
    import torch
    from triton.testing import do_bench  # 延迟导入，真正计时才需要设备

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
        # 保留原局部低采样标记；make_record 原字段列表不转录此标记。
        stats["low_sample"] = True
    return stats


def build_work_units(test_configs, tiling_configs):
    """保留原展开顺序，作为连续切片轴。"""
    return [(tc, til) for tc in test_configs for til in tiling_configs]


def select_work_units(work_units, begin, end):
    """保留连续 [begin,end) 切片及原参数错误路径。"""
    if begin is None and end is None:
        return work_units
    if begin is None or end is None:
        raise ValueError("--begin and --end must be provided together")
    if not (0 <= begin < end <= len(work_units)):
        raise ValueError(f"require 0 <= begin < end <= len(work_units)={len(work_units)}; "
                         f"got begin={begin}, end={end}")
    return work_units[begin:end]


def emit_record(fh, record):
    """逐条写入 JSONL 并 flush，保留原写入行为。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def make_inputs(test_config):
    """输入在闭包外准备；预归一化 k、标量 beta，FP32 零 h0 使用 B*T 行布局。"""
    B, H, K, T, V = (test_config[x] for x in ("B", "H", "K", "T", "V"))
    HV = H
    torch.manual_seed(0)
    q = torch.randn(B, T, H, K, device=DEVICE, dtype=DTYPE)
    k = F.normalize(torch.randn(B, T, H, K, device=DEVICE, dtype=DTYPE), p=2, dim=-1)
    v = torch.randn(B, T, HV, V, device=DEVICE, dtype=DTYPE)
    g = F.logsigmoid(torch.randn(B, T, HV, device=DEVICE, dtype=torch.float32))
    beta = torch.sigmoid(torch.randn(B, T, HV, device=DEVICE, dtype=torch.float32))
    h0 = torch.zeros(B * T, HV, V, K, device=DEVICE, dtype=torch.float32)
    return {"q": q, "k": k, "v": v, "g": g, "beta": beta, "h0": h0, "scale": K**-0.5}


def bench(test_config, tiling_config):
    inputs = make_inputs(test_config)
    BV = tiling_config["BV"]
    num_warps, num_stages = tiling_config["num_warps"], tiling_config["num_stages"]

    # 每次读取同一个 h0，非原地返回 state 不作为下次输入；不累积修改初始 state。
    def run():
        fused_recurrent_gated_delta_rule_fwd(
            q=inputs["q"],
            k=inputs["k"],
            v=inputs["v"],
            g=inputs["g"],
            beta=inputs["beta"],
            scale=inputs["scale"],
            initial_state=inputs["h0"],
            inplace_final_state=False,
            cu_seqlens=None,
            ssm_state_indices=None,
            num_accepted_tokens=None,
            use_qk_l2norm_in_kernel=False,
            BV_OVERRIDE=BV,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return timed_run(run)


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
    try:
        for tc, til in units:
            try:
                rec = make_record(tc, til, bench(tc, til))
            except Exception as exc:
                print(f"DROPPED_UNIT\t{tc}\t{til}\t{exc!r}", file=sys.stderr)
                continue
            if _fh is not None:
                emit_record(_fh, rec)
            if not args.json:
                print(
                    f"{rec['test_config']['params']} {rec['tiling_config']['params']} p50={rec['latency_us']:>10.2f}us")
    finally:
        if _fh is not None:
            _fh.close()


if __name__ == "__main__":
    main()
