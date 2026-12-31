# SPDX-License-Identifier: Apache-2.0
# 修改说明：增加固定来源与许可路径；删除历史数据库观测、内部辅助说明，保留 benchmark 行为。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c；许可全文：../licenses/Apache-2.0.txt。
# 本实例未验收为 CI 默认实例。
"""Bench for _fwd_kernel (SGLang extend/prefill attention over a paged KV cache).

Upstream: python/sglang/srt/layers/attention/triton_ops/extend_attention.py @ 3306233
(source.py header).

Timed region (B23): one call of the upstream wrapper extend_attention_fwd (source.py:462),
which launches _fwd_kernel once on grid (batch, head, cdiv(max_len_extend, BLOCK_M))
(source.py:535). Inputs are built outside it in bench().

The wrapper picked BLOCK_M/BLOCK_N/num_warps from an arch+Lq ladder
(_get_block_sizes_for_extend_attention, source.py:37-106) and hardcoded num_stages=1.
The ladder is a default policy, not the kernel's capability -- these are plain
constexpr knobs -- so the fixed MR source.py grew BLOCK_M_OVERRIDE /
BLOCK_N_OVERRIDE plus num_warps / num_stages params (unset -> the upstream value)
and the sweep now reaches the launch.

Metric (B11): latency only. Upstream's benchmark for this kernel reports runtime and defines no
FLOP/bytes formula.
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
from source import extend_attention_fwd  # noqa: E402

DEVICE = triton.runtime.driver.active.get_active_torch_device()

TARGET_KERNEL = "_fwd_kernel"
ENTRYPOINT = "extend_attention_fwd"
# One physical line on purpose: B18 reads this constant with a single-line regex.
TRIGGER = "default path of extend_attention_fwd (source.py:462): is_causal=True, custom_mask=None so USE_CUSTOM_MASK is False, sinks=None so HAS_SINK is False, sliding_window_size=-1, lse_extend=None so STORE_LSE is False, skip_prefix/skip_extend both False. grid = (batch, head, cdiv(max_len_extend, BLOCK_M)) (source.py:535), one launch of _fwd_kernel. dtype bf16 on q/k/v"
LAUNCHED_KERNELS = [TARGET_KERNEL]

BENCH_SHARD_SIZE = 0
MIN_RUNS = 20
MAX_REP_PASSES = 4

DTYPE = torch.bfloat16
DTYPE_NAME = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}

SHAPE_PROVENANCE = ("upstream_bench",
                    ("upstream_bench: sglang's own benchmark/kernels/sliding_window_attention_triton/"
                     "bench_triton_swa_kernel.py drives this exact entry point (imports extend_attention_fwd at "
                     ":8, calls it at :178). Its Benchmark args pin B=32, H_Q=64, H_KV=8, D=128 (GQA 8:1), bf16, "
                     "warmup 25 / rep 100 (:228-238), and it sweeps N_CTX over [1024, 2048, 4096, 8192] (:211). "
                     "_build_batch draws both b_seq_len_prefix and b_seq_len_extend per request from "
                     "[1, N_CTX/2) (:88-92), so the representative steady-state point is prefix = extend = "
                     "N_CTX/4. sglang is checked out at 3306233 (source.py header), so this is first-hand. The "
                     "rows: ext=512/pref=512 (N_CTX=2048), ext=2048/pref=2048 (N_CTX=8192); ext=512/pref=0 keeps "
                     "the pure-extend regime the kernel also serves (the upstream draw includes short prefixes); "
                     "and D=64 with ext=pref=1024 covers the head_dim-64 layout that sglang's second driver, "
                     "benchmark/bench_attention_sink/bench_attention_sink_triton.py:11-14,135-139 (H_Q=64, "
                     "H_KV=8, D=64), exercises. REVERSAL CHECK: B=32 concurrent prefill requests, 64 query heads "
                     "over 8 KV heads (GQA 8:1) at head_dim 128, is a Llama-3-8B class prefill chunk; the "
                     "prefix/extend split is exactly how a chunked-prefill step appends new tokens to a cached "
                     "context"))
SHAPE_PROVENANCE_OVERRIDES = {}

# TILING AXES (B13) -- one axis per line. The wrapper has no @triton.autotune; upstream's value
# is whatever _get_block_sizes_for_extend_attention returns for this arch+Lq, so "upstream's
# value" is that ladder's output, cited by its branch.
#   BLOCK_M -- constexpr at source.py:281, upstream's SM90 value is 128 for Lq<=128 (source.py:79-80, the CUDA_CAPABILITY[0]>=9 branch). Axis: changing it moves only grid dim 2 cdiv(max_len_extend, BLOCK_M) (source.py:535) and every load is masked by mask_m = (cur_block_m*BLOCK_M + offs_m) < cur_seq_len_extend (source.py:314). Welded shut in the ladder; repaired via BLOCK_M_OVERRIDE (source.py:493,518). Swept 64/128.
#   BLOCK_N -- constexpr at source.py:282, upstream's SM90 value is 64 for Lq<=128 (source.py:79-80). Axis: no input shape depends on it, it only steps the two KV loops (source.py:356,458) and out-of-range keys are masked. Repaired via BLOCK_N_OVERRIDE (source.py:494,519). Swept 64/128.
#   num_warps -- launch metaparameter, upstream 4 if Lq<=64 else 8 (source.py:104). Swept 4/8 past its D<=64 / D>=128 split.
#   num_stages -- launch metaparameter that upstream hardcodes to 1 (source.py:536); it names no other value. The kernel body has two tl.range KV loops (source.py:356,458) with loop-carried loads, so the pipeliner has something to stage. Pinned at 1 to match upstream: raising it on this kernel's [BLOCK_M, BLOCK_DV] fp32 accumulator (source.py:351) mostly spills, so the axis is present as a knob but not swept off upstream's value here.


def get_test_configs():
    """Problem sizes only (B7). B/H/D and the N_CTX-derived ext/pref come from the SWA
    benchmark (bench_triton_swa_kernel.py:211,228-238,88-92); full note in SHAPE_PROVENANCE."""
    return [
        {"B": 32, "H_Q": 64, "H_KV": 8, "D": 128, "ext": 512, "pref": 0},
        {"B": 32, "H_Q": 64, "H_KV": 8, "D": 128, "ext": 512, "pref": 512},
        {"B": 32, "H_Q": 64, "H_KV": 8, "D": 128, "ext": 2048, "pref": 2048},
        {"B": 32, "H_Q": 64, "H_KV": 8, "D": 64, "ext": 1024, "pref": 1024},
    ]


def get_tiling_configs():
    """B13: BLOCK_M/BLOCK_N around the ladder's SM90 (128, 64) point, num_warps across its
    4/8 split; num_stages pinned at upstream's 1 (see TILING AXES). 2 x 2 x 2 = 8 cells."""
    return [{"BLOCK_M": bm, "BLOCK_N": bn, "num_warps": w, "num_stages": 1}
            for bm in (64, 128)
            for bn in (64, 128)
            for w in (4, 8)]


# 保留固定 MR 的公共计时与切片函数；不用于独立 CI 验收。
def _timing_stats(all_ms, warmup_ms, rep_ms):
    """Raw per-iteration samples (ms) -> the record's measurement fields (us)."""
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
        # Local-only marker for reports; DB consumers derive it from n_runs.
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
    """追加一条 JSONL 记录并 flush。"""
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def bench(test_config, tiling_config):
    """Build the extend tensors and the paged KV cache outside the closure (B23), then time one
    wrapper call. All four tiling values reach the launch (BLOCK_M_OVERRIDE -> source.py:518,
    BLOCK_N_OVERRIDE -> :519, num_warps -> :520, num_stages -> :536), so no axis is silently
    dead. Seed fixed; the kernel has no data-dependent control flow beyond the indptr lengths.
    """
    B, HQ, HKV, D = test_config["B"], test_config["H_Q"], test_config["H_KV"], test_config["D"]
    ext, pref = test_config["ext"], test_config["pref"]
    total_ext, total_pref = B * ext, B * pref

    torch.manual_seed(0)
    kv_indptr = (torch.arange(0, (B + 1) * pref, pref, device=DEVICE, dtype=torch.int32) if pref > 0 else torch.zeros(
        B + 1, device=DEVICE, dtype=torch.int32))
    kv_indices = (torch.arange(total_pref, device=DEVICE, dtype=torch.int64) if pref > 0 else torch.empty(
        0, device=DEVICE, dtype=torch.int64))
    q_e = torch.randn(total_ext, HQ, D, device=DEVICE, dtype=DTYPE)
    k_e = torch.randn(total_ext, HKV, D, device=DEVICE, dtype=DTYPE)
    v_e = torch.randn(total_ext, HKV, D, device=DEVICE, dtype=DTYPE)
    o_e = torch.empty(total_ext, HQ, D, device=DEVICE, dtype=DTYPE)
    k_buf = torch.randn(max(total_pref, 1), HKV, D, device=DEVICE, dtype=DTYPE)
    v_buf = torch.randn(max(total_pref, 1), HKV, D, device=DEVICE, dtype=DTYPE)
    qo_indptr = torch.arange(0, (B + 1) * ext, ext, device=DEVICE, dtype=torch.int32)
    sm_scale = 1.0 / (D**0.5)

    def run():
        extend_attention_fwd(
            q_e,
            k_e,
            v_e,
            o_e,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask=None,
            is_causal=True,
            mask_indptr=None,
            max_len_extend=ext,
            k_scale=1.0,
            v_scale=1.0,
            sm_scale=sm_scale,
            BLOCK_M_OVERRIDE=tiling_config["BLOCK_M"],
            BLOCK_N_OVERRIDE=tiling_config["BLOCK_N"],
            num_warps=tiling_config["num_warps"],
            num_stages=tiling_config["num_stages"],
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
