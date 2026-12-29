# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/chunk_fwd_kernel_h_reduction_triton_fla/test.py。
# 修改说明：保留原版权、MIT SPDX、两阶段 wrapper 与测试正文；增加许可与真实参考范围。
# FLA MIT 全文：../licenses/flash-linear-attention-MIT.txt；内部新增测试已获公开授权，另适用仓库根 MIT LICENSE。
# 公开 host wrapper 对照：fla-org/flash-linear-attention @ 15bab370c7bf372feee445a81dc30f9ca7454786，fla/ops/common/chunk_h_parallel.py。
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# 本地 wrapper 是固定 MR 的定长改写，不含 gate 向量、初始/final state 或 varlen 准备路径，不声称上游整文件原样。
# 比较手动两阶段 launch 与同一组内核的本地 wrapper，不是独立 PyTorch 数学参考；本实例未验收为独立 CI 正确性配置。
# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang
# Test: chunk_fwd_kernel_h_reduction_triton_fla
# Verifies: runs parallel first to get h, then tests reduction matches full fwd wrapper.

import pytest
import torch
import triton

# 本地 lint 兼容修改：常量声明移至导入后；导入、设备查询及测试执行顺序不变。
from source import (
    chunk_fwd_kernel_h_parallel,
    chunk_fwd_kernel_h_reduction,
)

TARGET_KERNEL = "chunk_fwd_kernel_h_reduction"

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# ---------------------------------------------------------------------------
# Inline wrapper (replacing deleted host-side chunk_fwd_h)
# ---------------------------------------------------------------------------


def chunk_fwd_h(k, v, g, BK, BV, num_warps, num_stages, states_in_fp32, chunk_size):
    """Host wrapper: parallel + reduction to compute h."""
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = triton.cdiv(T, BT)
    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)

    h = k.new_empty(B, NT, H, K, V, dtype=torch.float32 if states_in_fp32 else k.dtype)

    # Step 1: parallel
    grid = (NK * NV, NT, B * H)
    chunk_fwd_kernel_h_parallel[grid](
        k=k,
        v=v,
        h=h,
        g=g,
        gk=None,
        gv=None,
        h0=None,
        ht=None,
        cu_seqlens=None,
        chunk_indices=None,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=True,
        USE_GK=False,
        USE_GV=False,
        USE_INITIAL_STATE=False,
        STORE_FINAL_STATE=False,
        IS_VARLEN=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    # Step 2: reduction
    grid = (NK, NV, B * H)
    chunk_fwd_kernel_h_reduction[grid](
        h=h,
        g=g,
        gk=None,
        gv=None,
        kvt=None,
        ht=None,
        cu_seqlens=None,
        chunk_offsets=None,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=True,
        USE_GK=False,
        USE_GV=False,
        STORE_FINAL_STATE=False,
        IS_VARLEN=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return h, None


# ---------------------------------------------------------------------------
# Test shapes
# ---------------------------------------------------------------------------

SHAPES = [
    (2, 128, 4, 64, 64),
    (1, 256, 2, 32, 32),
    (4, 64, 8, 64, 64),
]

DTYPES = [torch.float32, torch.bfloat16]


@pytest.mark.parametrize("B,T,H,K,V", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fwd_reduction_matches_full_wrapper(B, T, H, K, V, dtype):
    """Run parallel to get h, then run reduction. Compare with full chunk_fwd_h."""
    BT = 64
    BK = min(64, K)
    BV = min(64, V)
    NT = triton.cdiv(T, BT)

    k = torch.randn(B, T, H, K, device=DEVICE, dtype=dtype)
    v = torch.randn(B, T, H, V, device=DEVICE, dtype=dtype)
    g = torch.randn(B, T, H, device=DEVICE, dtype=torch.float32) * 0.1

    # Reference: full wrapper (parallel + reduction)
    h_ref, _ = chunk_fwd_h(k, v, g=g, BK=BK, BV=BV, num_warps=4, num_stages=2, states_in_fp32=True, chunk_size=BT)

    # Manual: step 1 - parallel
    h_manual = k.new_empty(B, NT, H, K, V, dtype=torch.float32)
    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)
    grid = (NK * NV, NT, B * H)
    chunk_fwd_kernel_h_parallel[grid](
        k=k,
        v=v,
        h=h_manual,
        g=g,
        gk=None,
        gv=None,
        h0=None,
        ht=None,
        cu_seqlens=None,
        chunk_indices=None,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=True,
        USE_GK=False,
        USE_GV=False,
        USE_INITIAL_STATE=False,
        STORE_FINAL_STATE=False,
        IS_VARLEN=False,
        num_warps=4,
        num_stages=2,
    )

    # Step 2 - reduction
    grid = (NK, NV, B * H)
    chunk_fwd_kernel_h_reduction[grid](
        h=h_manual,
        g=g,
        gk=None,
        gv=None,
        kvt=None,
        ht=None,
        cu_seqlens=None,
        chunk_offsets=None,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=True,
        USE_GK=False,
        USE_GV=False,
        STORE_FINAL_STATE=False,
        IS_VARLEN=False,
        num_warps=4,
        num_stages=2,
    )

    # After reduction, h_manual should match h_ref
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(h_manual, h_ref, atol=atol, rtol=1e-3), \
        f"Mismatch: max diff = {(h_manual - h_ref).abs().max().item()}"


@pytest.mark.parametrize("B,T,H,K,V", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fwd_reduction_finite(B, T, H, K, V, dtype):
    """Verify output is finite after reduction."""
    BT = 64
    BK = min(64, K)
    BV = min(64, V)

    k = torch.randn(B, T, H, K, device=DEVICE, dtype=dtype)
    v = torch.randn(B, T, H, V, device=DEVICE, dtype=dtype)
    g = torch.randn(B, T, H, device=DEVICE, dtype=torch.float32) * 0.1

    h, _ = chunk_fwd_h(k, v, g=g, BK=BK, BV=BV, num_warps=4, num_stages=2, states_in_fp32=True, chunk_size=BT)

    assert torch.isfinite(h).all(), "h contains non-finite values after reduction"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
