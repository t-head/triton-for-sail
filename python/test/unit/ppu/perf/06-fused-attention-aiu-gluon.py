# PPU Gluon AIU flash-attention forward + backward performance benchmark (PPU0010/PPU0015).
#
# Gluon counterpart of 06-fused-attention-aiu.py (fwd and bwd).

import functools
import importlib.util
import os

import pytest
import torch

import triton
from triton.compiler import max_shared_mem
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.ppu import ppu0010, ppu0015
from triton.experimental.gluon.language.ppu import PPUMMADistributedLayout, PPUAIUSharedLayout

DEVICE = triton.runtime.driver.active.get_active_torch_device()


# Forward
def get_ppu_version():
    capability = torch.cuda.get_device_capability()
    if capability == (8, 0):
        return 1
    if capability == (8, 9):
        return 2
    raise RuntimeError(f"PPU Gluon FA requires PPU0010/0015, got capability {capability}")


@gluon.constexpr_function
def pick_fa_mma_layout(num_warps, version):
    return PPUMMADistributedLayout(version=[version, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 16],
                                   vec_size=1 if version == 1 else 2)


@gluon.constexpr_function
def get_mma_result_layout(mma_layout, N):
    # Same epilogue layout picker as the Gluon GEMM (fp16 output).
    wm, wn = mma_layout.warps_per_cta
    vec = 8
    while vec >= 1:
        tpw1 = N // (vec * wn)
        if N % (vec * wn) == 0 and 1 <= tpw1 <= 32 and 32 % tpw1 == 0:
            return ttgl.BlockedLayout(size_per_thread=[1, vec], threads_per_warp=[32 // tpw1, tpw1],
                                      warps_per_cta=[wm, wn], order=[1, 0])
        vec //= 2
    return None


FA_CONFIGS = [
    triton.Config({'BLOCK_M': BM, 'BLOCK_N': BN, 'num_buffers': nb}, num_warps=w)
    for BM in [64, 128, 256]
    for BN in [32, 64]
    for nb in [2, 3, 4, 7]
    for w in [4, 8]
]

# For HEAD_DIM=64: only these configs ever win or land within 2% of the winner.
FA_KEEP_D64 = {(64, 64, 2, 4), (64, 64, 3, 4), (128, 64, 2, 8), (128, 64, 3, 4), (128, 64, 3, 8), (64, 32, 3, 4)}
BWD_KEEP_D64 = {(32, 32, 3, 8), (64, 64, 2, 8), (32, 32, 2, 8), (32, 64, 3, 8), (64, 32, 2, 8), (32, 32, 2, 4)}


def get_gluon_configs(head_dim, fp8_v=False):
    version = get_ppu_version()
    if fp8_v and version != 2:
        return []
    elem_bits = 8 if fp8_v else 16
    elem_bytes = elem_bits // 8
    smem_budget = max_shared_mem(triton.runtime.driver.active.get_current_device())
    configs = []
    for c in FA_CONFIGS:
        BM, BN, num_buffers = c.kwargs['BLOCK_M'], c.kwargs['BLOCK_N'], c.kwargs['num_buffers']
        num_warps = c.num_warps
        if head_dim == 64 and (BM, BN, num_buffers, num_warps) not in FA_KEEP_D64:
            continue
        if BM < 16 * num_warps:
            continue
        if not (16 <= BN <= head_dim and BN % 16 == 0):
            continue
        mma_layout = pick_fa_mma_layout(num_warps, version)
        if get_mma_result_layout(mma_layout, head_dim) is None:
            continue
        try:
            PPUAIUSharedLayout.get_default_for(num_warps, [BM, head_dim], elem_bits, version_major=version)
            PPUAIUSharedLayout.get_default_for(num_warps, [head_dim, BN], elem_bits, version_major=version,
                                               order=[0, 1])
            # fp8 V must be K-major (order=[0,1]); fp16 V is N-major.
            PPUAIUSharedLayout.get_default_for(num_warps, [BN, head_dim], elem_bits, version_major=version,
                                               order=[0, 1] if fp8_v else [1, 0])
        except (ValueError, AssertionError):
            continue
        # K and V rings plus the single Q tile.
        if num_buffers * 2 * BN * head_dim * elem_bytes + BM * head_dim * elem_bytes > smem_budget:
            continue
        configs.append(c)
    return configs


@functools.lru_cache(maxsize=None)
def get_autotuned_kernel(head_dim, fp8_v=False):
    configs = get_gluon_configs(head_dim, fp8_v)
    if not configs:
        raise RuntimeError(f"No valid Gluon FA configs for HEAD_DIM={head_dim} fp8={fp8_v}")
    return triton.autotune(configs=configs, key=["N_CTX", "HEAD_DIM", "STAGE", "fp8_v"])(_attn_fwd_aiu_gluon)


@gluon.jit
def issue_kv_loads(copy_idx, k_smem, v_smem, k_ptr, v_ptr, lo, num_tiles, HEAD_DIM: ttgl.constexpr,
                   N_CTX: ttgl.constexpr, BLOCK_N: ttgl.constexpr, num_buffers: ttgl.constexpr):
    # Always commit a group (empty when past the last tile) so the outstanding
    # group count stays uniform and wait_group can use constexpr counts.
    if copy_idx < num_tiles:
        start_n = lo + copy_idx * BLOCK_N
        ppu0010.aiu.aiu_load(k_smem.index(copy_idx % num_buffers), k_ptr, [0, start_n], [HEAD_DIM, N_CTX])
        ppu0010.aiu.aiu_load(v_smem.index(copy_idx % num_buffers), v_ptr, [start_n, 0], [N_CTX, HEAD_DIM])
    ppu0010.async_copy.commit_group()
    return copy_idx + 1


@gluon.jit
def perform_tile(read_idx, k_smem, v_smem, q, acc, m_i, l_i, offs_m, offs_n, lo, qk_scale, mma_layout: ttgl.constexpr,
                 BLOCK_M: ttgl.constexpr, BLOCK_N: ttgl.constexpr, num_buffers: ttgl.constexpr, MASKED: ttgl.constexpr,
                 fp8_v: ttgl.constexpr):
    start_n = lo + read_idx * BLOCK_N
    # kWidth = 32 / element bitwidth
    k_width: ttgl.constexpr = 4 if fp8_v else 2
    k_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=k_width)
    k = k_smem.index(read_idx % num_buffers).load(k_op_lay)
    # -- compute qk ----
    qk_acc = ttgl.full([BLOCK_M, BLOCK_N], 0.0, ttgl.float32, layout=mma_layout)
    if mma_layout.version[0] == 1:
        qk = ppu0010.mma_v1(q, k, qk_acc)
    else:
        qk = ppu0015.mma_v2(q, k, qk_acc)
    if MASKED:
        mask = offs_m[:, None] >= (start_n + offs_n[None, :])
        qk = ttgl.where(mask, qk * qk_scale, float("-inf"))
        m_ij = ttgl.maximum(m_i, ttgl.max(qk, 1))
        qk = qk - m_ij[:, None]
    else:
        qk = qk * qk_scale
        m_ij = ttgl.maximum(m_i, ttgl.max(qk, 1))
        qk = qk - m_ij[:, None]
    p = ttgl.exp2(qk)
    l_ij = ttgl.sum(p, 1)
    # -- update m_i and l_i
    alpha = ttgl.exp2(m_i - m_ij)
    l_i = l_i * alpha + l_ij
    # -- update output accumulator --
    acc = acc * ttgl.expand_dims(alpha, 1)
    # update acc

    p_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=k_width)
    if fp8_v:
        p_op = ttgl.convert_layout(p.to(ttgl.float8e5), p_op_lay)
    else:
        p_op = ttgl.convert_layout(p.to(ttgl.float16), p_op_lay)
    v_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=k_width)
    v = v_smem.index(read_idx % num_buffers).load(v_op_lay)
    if mma_layout.version[0] == 1:
        acc = ppu0010.mma_v1(p_op, v, acc)
    else:
        acc = ppu0015.mma_v2(p_op, v, acc)
    # update m_i and l_i
    m_i = m_ij
    return read_idx + 1, acc, m_i, l_i


@gluon.jit
def _attn_fwd_inner_aiu_gluon(acc, l_i, m_i, q, k_smem, v_smem, k_ptr, v_ptr, lo, hi, qk_scale, offs_m, offs_n,
                              mma_layout: ttgl.constexpr, HEAD_DIM: ttgl.constexpr, N_CTX: ttgl.constexpr,
                              BLOCK_M: ttgl.constexpr, BLOCK_N: ttgl.constexpr, num_buffers: ttgl.constexpr,
                              MASKED: ttgl.constexpr, fp8_v: ttgl.constexpr):
    # range of values handled by this stage: [lo, hi)
    num_tiles = (hi - lo) // BLOCK_N
    prefetch: ttgl.constexpr = num_buffers - 1
    copy_idx = 0
    read_idx = 0
    # loop over k, v and update accumulator. Gluon has no compiler pipelining pass,
    # so this NB-buffer ring is the manual analogue of the baseline's num_stages.
    # Prologue: fill the ring (empty groups past num_tiles keep accounting uniform).
    for _ in ttgl.static_range(prefetch):
        copy_idx = issue_kv_loads(copy_idx, k_smem, v_smem, k_ptr, v_ptr, lo, num_tiles, HEAD_DIM, N_CTX, BLOCK_N,
                                  num_buffers)
    # Steady state: issue the next tile before consuming the current one so the
    # async copy overlaps the softmax/MMA dependency chain.
    for _ in range(num_tiles - prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1)
        copy_idx = issue_kv_loads(copy_idx, k_smem, v_smem, k_ptr, v_ptr, lo, num_tiles, HEAD_DIM, N_CTX, BLOCK_N,
                                  num_buffers)
        read_idx, acc, m_i, l_i = perform_tile(read_idx, k_smem, v_smem, q, acc, m_i, l_i, offs_m, offs_n, lo, qk_scale,
                                               mma_layout, BLOCK_M, BLOCK_N, num_buffers, MASKED, fp8_v)
    # Drain: constexpr wait counts; guard performs for short/empty tile ranges.
    for i in ttgl.static_range(prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1 - i)
        if read_idx < num_tiles:
            read_idx, acc, m_i, l_i = perform_tile(read_idx, k_smem, v_smem, q, acc, m_i, l_i, offs_m, offs_n, lo,
                                                   qk_scale, mma_layout, BLOCK_M, BLOCK_N, num_buffers, MASKED, fp8_v)
    return acc, l_i, m_i


@gluon.jit
def _attn_fwd_aiu_gluon(Q, K, V, sm_scale, M, Out,  #
                        stride_qz, stride_qh, stride_qm, stride_qk,  #
                        stride_kz, stride_kh, stride_kn, stride_kk,  #
                        stride_vz, stride_vh, stride_vk, stride_vn,  #
                        stride_oz, stride_oh, stride_om, stride_on,  #
                        Z, H, N_CTX: ttgl.constexpr, HEAD_DIM: ttgl.constexpr,  #
                        BLOCK_M: ttgl.constexpr, BLOCK_N: ttgl.constexpr, STAGE: ttgl.constexpr,  #
                        num_buffers: ttgl.constexpr, num_warps: ttgl.constexpr, VERSION: ttgl.constexpr,
                        fp8_v: ttgl.constexpr):
    ttgl.static_assert(BLOCK_N <= HEAD_DIM)
    ttgl.static_assert(BLOCK_M >= 16 * num_warps, "chained-dot layout requires BLOCK_M >= 16*num_warps")
    ttgl.static_assert(num_buffers >= 2, "expected at least 2 buffers")
    ttgl.static_assert(N_CTX % BLOCK_N == 0, "tile loop floors (hi - lo) // BLOCK_N; no partial K/V tile handling")
    ttgl.static_assert(not fp8_v or VERSION == 2, "gluon fp8 FA requires PPU0015 (native fp8 MMA is v2-only)")
    start_m = ttgl.program_id(0)
    off_hz = ttgl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    qvk_offset = off_z.to(ttgl.int64) * stride_qz + off_h.to(ttgl.int64) * stride_qh
    q_ptr = Q + qvk_offset
    k_ptr = K + qvk_offset
    v_ptr = V + qvk_offset
    o_ptr = Out + qvk_offset

    # gluon uses explicit AIU shared-memory views
    mma_layout: ttgl.constexpr = pick_fa_mma_layout(num_warps, VERSION)
    elem_bits: ttgl.constexpr = 8 if fp8_v else 16
    elem_ty: ttgl.constexpr = ttgl.float8e5 if fp8_v else ttgl.float16
    aiu_q: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_M, HEAD_DIM], elem_bits,
                                                               version_major=VERSION)
    aiu_k: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [HEAD_DIM, BLOCK_N], elem_bits,
                                                               version_major=VERSION, order=[0, 1])
    # fp8 dot operands must be K-major: V smem order=[0,1] makes BLOCK_N (the PV
    # reduction dim) the contiguous channel, matching the physical [D, N_CTX]
    # fp8 V (host permute trick). fp16 V stays N-major order=[1,0].
    aiu_v: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_N, HEAD_DIM], elem_bits,
                                                               version_major=VERSION, order=[0, 1] if fp8_v else [1, 0])
    q_smem = ttgl.allocate_shared_memory(elem_ty, [BLOCK_M, HEAD_DIM], aiu_q)
    k_smem = ttgl.allocate_shared_memory(elem_ty, [num_buffers, HEAD_DIM, BLOCK_N], aiu_k)
    v_smem = ttgl.allocate_shared_memory(elem_ty, [num_buffers, BLOCK_N, HEAD_DIM], aiu_v)

    slice_m: ttgl.constexpr = ttgl.SliceLayout(1, mma_layout)
    # initialize offsets
    offs_m = start_m * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=slice_m)
    offs_n = ttgl.arange(0, BLOCK_N, layout=ttgl.SliceLayout(0, mma_layout))
    # initialize pointer to m and l
    m_i = ttgl.full([BLOCK_M], float("-inf"), ttgl.float32, layout=slice_m)
    l_i = ttgl.full([BLOCK_M], 1.0, ttgl.float32, layout=slice_m)
    acc = ttgl.full([BLOCK_M, HEAD_DIM], 0.0, ttgl.float32, layout=mma_layout)
    # load scales
    qk_scale = sm_scale
    qk_scale *= 1.44269504  # 1/log(2)
    # load q: it will stay in SRAM throughout
    ppu0010.aiu.aiu_load(q_smem, q_ptr, [start_m * BLOCK_M, 0], [N_CTX, HEAD_DIM])
    ppu0010.async_copy.commit_group()
    ppu0010.async_copy.wait_group(0)
    q_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=4 if fp8_v else 2)
    q = q_smem.load(q_op_lay)

    # stage 1: off-band
    # For causal = True, STAGE = 3: lo, hi = 0, start_m * BLOCK_M
    # For causal = False, STAGE = 1: lo, hi = 0, N_CTX
    if STAGE & 1:
        if STAGE == 3:
            lo, hi = 0, start_m * BLOCK_M
        else:
            lo, hi = 0, N_CTX
        acc, l_i, m_i = _attn_fwd_inner_aiu_gluon(acc, l_i, m_i, q, k_smem, v_smem, k_ptr, v_ptr, lo, hi, qk_scale,
                                                  offs_m, offs_n, mma_layout, HEAD_DIM, N_CTX, BLOCK_M, BLOCK_N,
                                                  num_buffers, False, fp8_v)
    # stage 2: on-band
    if STAGE & 2:
        lo = start_m * BLOCK_M
        hi = (start_m + 1) * BLOCK_M
        acc, l_i, m_i = _attn_fwd_inner_aiu_gluon(acc, l_i, m_i, q, k_smem, v_smem, k_ptr, v_ptr, lo, hi, qk_scale,
                                                  offs_m, offs_n, mma_layout, HEAD_DIM, N_CTX, BLOCK_M, BLOCK_N,
                                                  num_buffers, True, fp8_v)

    # epilogue
    m_i += ttgl.log2(l_i)
    acc = acc / ttgl.expand_dims(l_i, 1)

    out_lay: ttgl.constexpr = get_mma_result_layout(mma_layout, HEAD_DIM)
    ttgl.static_assert(out_lay is not None)
    o = ttgl.convert_layout(acc, out_lay).to(o_ptr.dtype.element_ty)
    offs_m_out = start_m * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, out_lay))
    offs_d = ttgl.arange(0, HEAD_DIM, layout=ttgl.SliceLayout(0, out_lay))
    o_ptrs = o_ptr + offs_m_out[:, None] * stride_om + offs_d[None, :] * stride_on
    ttgl.store(o_ptrs, o, mask=offs_m_out[:, None] < N_CTX)
    m_out = ttgl.convert_layout(m_i, ttgl.SliceLayout(1, out_lay))
    ttgl.store(M + off_hz * N_CTX + offs_m_out, m_out, mask=offs_m_out < N_CTX)


# Backward


@gluon.jit
def _dot_gluon(a, b, acc, VERSION: ttgl.constexpr):
    if VERSION == 1:
        return ppu0010.mma_v1(a, b, acc)
    else:
        return ppu0015.mma_v2(a, b, acc)


@gluon.jit
def _attn_bwd_preprocess_gluon(O, DO, Delta, Z, H, N_CTX: ttgl.constexpr, BLOCK_M: ttgl.constexpr,
                               HEAD_DIM: ttgl.constexpr, num_warps: ttgl.constexpr):
    lay: ttgl.constexpr = ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 32],
                                             warps_per_cta=[num_warps, 1], order=[1, 0])
    off_m = ttgl.program_id(0) * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, lay))
    off_hz = ttgl.program_id(1)
    off_n = ttgl.arange(0, HEAD_DIM, layout=ttgl.SliceLayout(0, lay))
    # load
    o = ttgl.load(O + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :])
    do = ttgl.load(DO + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :]).to(ttgl.float32)
    delta = ttgl.sum(o * do, 1)
    # write-back
    ttgl.store(Delta + off_hz * N_CTX + off_m, delta)


@gluon.jit
def _dkdv_issue(copy_idx, qT_smem, q_smem, do_smem, doT_smem, q_ptr, do_ptr, start_m, num_steps,
                BLOCK_M1: ttgl.constexpr, HEAD_DIM: ttgl.constexpr, N_CTX: ttgl.constexpr, num_buffers: ttgl.constexpr):
    if copy_idx < num_steps:
        curr_m = start_m + copy_idx * BLOCK_M1
        buf = copy_idx % num_buffers
        ppu0010.aiu.aiu_load(qT_smem.index(buf), q_ptr, [0, curr_m], [HEAD_DIM, N_CTX])
        ppu0010.aiu.aiu_load(q_smem.index(buf), q_ptr, [curr_m, 0], [N_CTX, HEAD_DIM])
        ppu0010.aiu.aiu_load(do_smem.index(buf), do_ptr, [curr_m, 0], [N_CTX, HEAD_DIM])
        ppu0010.aiu.aiu_load(doT_smem.index(buf), do_ptr, [0, curr_m], [HEAD_DIM, N_CTX])
    ppu0010.async_copy.commit_group()
    return copy_idx + 1


@gluon.jit
def _dkdv_perform(read_idx, dk, dv, qT_smem, q_smem, do_smem, doT_smem, k, v, m_ptr, d_ptr, start_n, start_m,
                  BLOCK_M1: ttgl.constexpr, BLOCK_N1: ttgl.constexpr, mma_layout: ttgl.constexpr,
                  MASKED: ttgl.constexpr, VERSION: ttgl.constexpr, num_buffers: ttgl.constexpr):
    curr_m = start_m + read_idx * BLOCK_M1
    buf = read_idx % num_buffers
    op_a: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=2)
    op_b: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=2)
    offs_m = curr_m + ttgl.arange(0, BLOCK_M1, layout=ttgl.SliceLayout(0, mma_layout))
    offs_n = start_n + ttgl.arange(0, BLOCK_N1, layout=ttgl.SliceLayout(1, mma_layout))
    # Load m before computing qk to reduce pipeline stall.
    m = ttgl.load(m_ptr + offs_m)
    Di = ttgl.load(d_ptr + offs_m)
    qT = qT_smem.index(buf).load(op_b)
    qkT = _dot_gluon(k, qT, ttgl.full([BLOCK_N1, BLOCK_M1], 0.0, ttgl.float32, layout=mma_layout), VERSION)
    pT = ttgl.exp2(qkT - m[None, :])
    # Autoregressive masking.
    if MASKED:
        mask = offs_m[None, :] >= offs_n[:, None]
        pT = ttgl.where(mask, pT, 0.0)
    do = do_smem.index(buf).load(op_b)
    pT_op = ttgl.convert_layout(pT.to(ttgl.float16), op_a)
    # Compute dV.
    dv = _dot_gluon(pT_op, do, dv, VERSION)
    doT = doT_smem.index(buf).load(op_b)
    # Compute dP and dS.
    dpT = _dot_gluon(v, doT, ttgl.full([BLOCK_N1, BLOCK_M1], 0.0, ttgl.float32, layout=mma_layout), VERSION)
    dsT = pT * (dpT - Di[None, :])
    dsT_op = ttgl.convert_layout(dsT.to(ttgl.float16), op_a)
    q = q_smem.index(buf).load(op_b)
    dk = _dot_gluon(dsT_op, q, dk, VERSION)
    return read_idx + 1, dk, dv


@gluon.jit
def _attn_bwd_dkdv_gluon(dk, dv, q_ptr, k, v, do_ptr, m_ptr, d_ptr, stride_tok, stride_d, start_n, start_m, num_steps,
                         N_CTX: ttgl.constexpr, BLOCK_M1: ttgl.constexpr, BLOCK_N1: ttgl.constexpr,
                         HEAD_DIM: ttgl.constexpr, mma_layout: ttgl.constexpr, MASKED: ttgl.constexpr,
                         VERSION: ttgl.constexpr, num_warps: ttgl.constexpr, num_buffers: ttgl.constexpr):
    # Transposed views [HEAD_DIM, BLOCK_M1] (order=[0,1]) and natural [BLOCK_M1, HEAD_DIM].
    aiu_t: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [HEAD_DIM, BLOCK_M1], 16,
                                                               version_major=VERSION, order=[0, 1])
    aiu_n: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_M1, HEAD_DIM], 16,
                                                               version_major=VERSION)
    qT_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, HEAD_DIM, BLOCK_M1], aiu_t)
    q_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, BLOCK_M1, HEAD_DIM], aiu_n)
    do_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, BLOCK_M1, HEAD_DIM], aiu_n)
    doT_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, HEAD_DIM, BLOCK_M1], aiu_t)
    prefetch: ttgl.constexpr = num_buffers - 1
    copy_idx = 0
    read_idx = 0
    for _ in ttgl.static_range(prefetch):
        copy_idx = _dkdv_issue(copy_idx, qT_smem, q_smem, do_smem, doT_smem, q_ptr, do_ptr, start_m, num_steps,
                               BLOCK_M1, HEAD_DIM, N_CTX, num_buffers)
    for _ in range(num_steps - prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1)
        copy_idx = _dkdv_issue(copy_idx, qT_smem, q_smem, do_smem, doT_smem, q_ptr, do_ptr, start_m, num_steps,
                               BLOCK_M1, HEAD_DIM, N_CTX, num_buffers)
        read_idx, dk, dv = _dkdv_perform(read_idx, dk, dv, qT_smem, q_smem, do_smem, doT_smem, k, v, m_ptr, d_ptr,
                                         start_n, start_m, BLOCK_M1, BLOCK_N1, mma_layout, MASKED, VERSION, num_buffers)
    for i in ttgl.static_range(prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1 - i)
        if read_idx < num_steps:
            read_idx, dk, dv = _dkdv_perform(read_idx, dk, dv, qT_smem, q_smem, do_smem, doT_smem, k, v, m_ptr, d_ptr,
                                             start_n, start_m, BLOCK_M1, BLOCK_N1, mma_layout, MASKED, VERSION,
                                             num_buffers)
    return dk, dv


@gluon.jit
def _dq_issue(copy_idx, kT_smem, vT_smem, k_smem, k_ptr, v_ptr, start_n, num_steps, BLOCK_N2: ttgl.constexpr,
              HEAD_DIM: ttgl.constexpr, N_CTX: ttgl.constexpr, num_buffers: ttgl.constexpr):
    if copy_idx < num_steps:
        curr_n = start_n + copy_idx * BLOCK_N2
        buf = copy_idx % num_buffers
        ppu0010.aiu.aiu_load(kT_smem.index(buf), k_ptr, [0, curr_n], [HEAD_DIM, N_CTX])
        ppu0010.aiu.aiu_load(vT_smem.index(buf), v_ptr, [0, curr_n], [HEAD_DIM, N_CTX])
        ppu0010.aiu.aiu_load(k_smem.index(buf), k_ptr, [curr_n, 0], [N_CTX, HEAD_DIM])
    ppu0010.async_copy.commit_group()
    return copy_idx + 1


@gluon.jit
def _dq_perform(read_idx, dq, q, do, kT_smem, vT_smem, k_smem, m, Di, start_m, start_n, BLOCK_M2: ttgl.constexpr,
                BLOCK_N2: ttgl.constexpr, mma_layout: ttgl.constexpr, MASKED: ttgl.constexpr, VERSION: ttgl.constexpr,
                num_buffers: ttgl.constexpr):
    curr_n = start_n + read_idx * BLOCK_N2
    buf = read_idx % num_buffers
    op_a: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=2)
    op_b: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=2)
    offs_m = start_m + ttgl.arange(0, BLOCK_M2, layout=ttgl.SliceLayout(1, mma_layout))
    offs_n = curr_n + ttgl.arange(0, BLOCK_N2, layout=ttgl.SliceLayout(0, mma_layout))
    kT = kT_smem.index(buf).load(op_b)
    qk = _dot_gluon(q, kT, ttgl.full([BLOCK_M2, BLOCK_N2], 0.0, ttgl.float32, layout=mma_layout), VERSION)
    p = ttgl.exp2(qk - m[:, None])
    # Autoregressive masking.
    if MASKED:
        mask = offs_m[:, None] >= offs_n[None, :]
        p = ttgl.where(mask, p, 0.0)
    vT = vT_smem.index(buf).load(op_b)
    # Compute dP and dS.
    dp = _dot_gluon(do, vT, ttgl.full([BLOCK_M2, BLOCK_N2], 0.0, ttgl.float32, layout=mma_layout), VERSION)
    ds = p * (dp - Di[:, None])
    ds_op = ttgl.convert_layout(ds.to(ttgl.float16), op_a)
    k = k_smem.index(buf).load(op_b)
    # Compute dQ.
    dq = _dot_gluon(ds_op, k, dq, VERSION)
    return read_idx + 1, dq


@gluon.jit
def _attn_bwd_dq_gluon(dq, q, do, k_ptr, v_ptr, m, Di, stride_tok, stride_d, start_m, start_n, num_steps,
                       N_CTX: ttgl.constexpr, BLOCK_M2: ttgl.constexpr, BLOCK_N2: ttgl.constexpr,
                       HEAD_DIM: ttgl.constexpr, mma_layout: ttgl.constexpr, MASKED: ttgl.constexpr,
                       VERSION: ttgl.constexpr, num_warps: ttgl.constexpr, num_buffers: ttgl.constexpr):
    aiu_t: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [HEAD_DIM, BLOCK_N2], 16,
                                                               version_major=VERSION, order=[0, 1])
    aiu_n: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_N2, HEAD_DIM], 16,
                                                               version_major=VERSION)
    kT_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, HEAD_DIM, BLOCK_N2], aiu_t)
    vT_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, HEAD_DIM, BLOCK_N2], aiu_t)
    k_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, BLOCK_N2, HEAD_DIM], aiu_n)
    prefetch: ttgl.constexpr = num_buffers - 1
    copy_idx = 0
    read_idx = 0
    for _ in ttgl.static_range(prefetch):
        copy_idx = _dq_issue(copy_idx, kT_smem, vT_smem, k_smem, k_ptr, v_ptr, start_n, num_steps, BLOCK_N2, HEAD_DIM,
                             N_CTX, num_buffers)
    for _ in range(num_steps - prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1)
        copy_idx = _dq_issue(copy_idx, kT_smem, vT_smem, k_smem, k_ptr, v_ptr, start_n, num_steps, BLOCK_N2, HEAD_DIM,
                             N_CTX, num_buffers)
        read_idx, dq = _dq_perform(read_idx, dq, q, do, kT_smem, vT_smem, k_smem, m, Di, start_m, start_n, BLOCK_M2,
                                   BLOCK_N2, mma_layout, MASKED, VERSION, num_buffers)
    for i in ttgl.static_range(prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1 - i)
        if read_idx < num_steps:
            read_idx, dq = _dq_perform(read_idx, dq, q, do, kT_smem, vT_smem, k_smem, m, Di, start_m, start_n, BLOCK_M2,
                                       BLOCK_N2, mma_layout, MASKED, VERSION, num_buffers)
    return dq


@gluon.jit
def _attn_bwd_gluon(Q, K, V, sm_scale, DO, DQ, DK, DV, M, D,  #
                    stride_z, stride_h, stride_tok, stride_d,  #
                    H, N_CTX: ttgl.constexpr, BLOCK_M1: ttgl.constexpr, BLOCK_N1: ttgl.constexpr,
                    BLOCK_M2: ttgl.constexpr, BLOCK_N2: ttgl.constexpr, BLK_SLICE_FACTOR: ttgl.constexpr,
                    HEAD_DIM: ttgl.constexpr, num_buffers: ttgl.constexpr, num_warps: ttgl.constexpr,
                    VERSION: ttgl.constexpr):
    LN2: ttgl.constexpr = 0.6931471824645996
    ttgl.static_assert(num_buffers >= 2, "bwd ring requires num_buffers >= 2")
    bhid = ttgl.program_id(2)
    off_chz = (bhid * N_CTX).to(ttgl.int64)
    adj = (stride_h * (bhid % H) + stride_z * (bhid // H)).to(ttgl.int64)
    pid = ttgl.program_id(0)
    # offset pointers for batch/head
    Q += adj
    K += adj
    V += adj
    DO += adj
    DQ += adj
    DK += adj
    DV += adj
    M += off_chz
    D += off_chz

    mma_layout: ttgl.constexpr = pick_fa_mma_layout(num_warps, VERSION)
    op_a: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=2)
    aiu_kv: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_N1, HEAD_DIM], 16,
                                                                version_major=VERSION)
    # load scales
    offs_k = ttgl.arange(0, HEAD_DIM, layout=ttgl.SliceLayout(0, mma_layout))

    # ---- dK / dV: K,V resident; stream Q/DO over M. ----
    start_n = pid * BLOCK_N1
    start_m = start_n
    MASK_BLOCK_M1: ttgl.constexpr = BLOCK_M1 // BLK_SLICE_FACTOR
    offs_n = start_n + ttgl.arange(0, BLOCK_N1, layout=ttgl.SliceLayout(1, mma_layout))
    k_smem = ttgl.allocate_shared_memory(ttgl.float16, [BLOCK_N1, HEAD_DIM], aiu_kv)
    v_smem = ttgl.allocate_shared_memory(ttgl.float16, [BLOCK_N1, HEAD_DIM], aiu_kv)
    # load K and V: they stay in SRAM throughout the inner loop.
    ppu0010.aiu.aiu_load(k_smem, K, [start_n, 0], [N_CTX, HEAD_DIM])
    ppu0010.aiu.aiu_load(v_smem, V, [start_n, 0], [N_CTX, HEAD_DIM])
    ppu0010.async_copy.commit_group()
    ppu0010.async_copy.wait_group(0)
    k = k_smem.load(op_a)
    v = v_smem.load(op_a)
    dv = ttgl.full([BLOCK_N1, HEAD_DIM], 0.0, ttgl.float32, layout=mma_layout)
    dk = ttgl.full([BLOCK_N1, HEAD_DIM], 0.0, ttgl.float32, layout=mma_layout)

    num_steps = BLOCK_N1 // MASK_BLOCK_M1
    dk, dv = _attn_bwd_dkdv_gluon(dk, dv, Q, k, v, DO, M, D, stride_tok, stride_d, start_n, start_m, num_steps, N_CTX,
                                  MASK_BLOCK_M1, BLOCK_N1, HEAD_DIM, mma_layout, True, VERSION, num_warps, num_buffers)
    start_m += num_steps * MASK_BLOCK_M1
    num_steps = (N_CTX - start_m) // BLOCK_M1
    # Compute dK and dV for non-masked blocks.
    dk, dv = _attn_bwd_dkdv_gluon(dk, dv, Q, k, v, DO, M, D, stride_tok, stride_d, start_n, start_m, num_steps, N_CTX,
                                  BLOCK_M1, BLOCK_N1, HEAD_DIM, mma_layout, False, VERSION, num_warps, num_buffers)

    kv_ptrs = offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    ttgl.store(DV + kv_ptrs, dv.to(ttgl.float16))
    # Write back dK.
    dk = dk * sm_scale
    ttgl.store(DK + kv_ptrs, dk.to(ttgl.float16))

    # ---- dQ: Q,DO resident; stream K/V over N. ----
    start_m = pid * BLOCK_M2
    end_n = start_m + BLOCK_M2
    MASK_BLOCK_N2: ttgl.constexpr = BLOCK_N2 // BLK_SLICE_FACTOR
    offs_m = start_m + ttgl.arange(0, BLOCK_M2, layout=ttgl.SliceLayout(1, mma_layout))
    aiu_q: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_M2, HEAD_DIM], 16,
                                                               version_major=VERSION)
    q_smem = ttgl.allocate_shared_memory(ttgl.float16, [BLOCK_M2, HEAD_DIM], aiu_q)
    do_smem = ttgl.allocate_shared_memory(ttgl.float16, [BLOCK_M2, HEAD_DIM], aiu_q)
    ppu0010.aiu.aiu_load(q_smem, Q, [start_m, 0], [N_CTX, HEAD_DIM])
    ppu0010.aiu.aiu_load(do_smem, DO, [start_m, 0], [N_CTX, HEAD_DIM])
    ppu0010.async_copy.commit_group()
    ppu0010.async_copy.wait_group(0)
    q = q_smem.load(op_a)
    do = do_smem.load(op_a)
    dq = ttgl.full([BLOCK_M2, HEAD_DIM], 0.0, ttgl.float32, layout=mma_layout)
    m = ttgl.load(M + offs_m)
    Di = ttgl.load(D + offs_m)

    num_steps = BLOCK_M2 // MASK_BLOCK_N2
    # Compute dQ for masked (diagonal) blocks.
    dq = _attn_bwd_dq_gluon(dq, q, do, K, V, m, Di, stride_tok, stride_d, start_m, end_n - num_steps * MASK_BLOCK_N2,
                            num_steps, N_CTX, BLOCK_M2, MASK_BLOCK_N2, HEAD_DIM, mma_layout, True, VERSION, num_warps,
                            num_buffers)
    end_n -= num_steps * MASK_BLOCK_N2
    num_steps = end_n // BLOCK_N2
    # stage 2
    dq = _attn_bwd_dq_gluon(dq, q, do, K, V, m, Di, stride_tok, stride_d, start_m, end_n - num_steps * BLOCK_N2,
                            num_steps, N_CTX, BLOCK_M2, BLOCK_N2, HEAD_DIM, mma_layout, False, VERSION, num_warps,
                            num_buffers)
    # Write back dQ.
    dq = dq * LN2
    ttgl.store(DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d, dq.to(ttgl.float16))


# (BLOCK_M1, BLOCK_N2, num_warps, num_buffers).
BWD_CONFIGS = [(BM1, BN2, W, NB) for BM1 in [32, 64] for BN2 in [32, 64] for W in [4, 8] for NB in [2, 3]]


def get_bwd_configs(head_dim):
    version = get_ppu_version()
    smem_budget = max_shared_mem(triton.runtime.driver.active.get_current_device())
    configs = []
    for (BM1, BN2, num_warps, num_buffers) in BWD_CONFIGS:
        if head_dim == 64 and (BM1, BN2, num_buffers, num_warps) not in BWD_KEEP_D64:
            continue
        BN1 = BM2 = 128
        if BM2 < 16 * num_warps or BN1 % BM1 != 0 or BM2 % BN2 != 0:
            continue
        if BM1 // 2 < 16 or BN2 // 2 < 16:
            continue
        try:
            for shape, order in [([head_dim, BM1], [0, 1]), ([BM1, head_dim], None), ([head_dim, BN2], [0, 1]),
                                 ([BN2, head_dim], None), ([BN1, head_dim], None), ([BM2, head_dim], None)]:
                PPUAIUSharedLayout.get_default_for(num_warps, shape, 16, version_major=version, order=order)
        except (ValueError, AssertionError):
            continue
        # Configs that still exceed the real budget fail compilation and autotune prunes them.
        smem = 2 * 128 * head_dim * 2 + max(4 * num_buffers * BM1 * head_dim * 2,
                                            2 * 128 * head_dim * 2 + 3 * num_buffers * BN2 * head_dim * 2)
        if smem > smem_budget:
            continue
        configs.append(
            triton.Config({'BLOCK_M1': BM1, 'BLOCK_N2': BN2, 'num_buffers': num_buffers}, num_warps=num_warps))
    return configs


@functools.lru_cache(maxsize=None)
def get_autotuned_bwd_kernel(head_dim):
    configs = get_bwd_configs(head_dim)
    if not configs:
        raise RuntimeError(f"No valid Gluon FA bwd configs for HEAD_DIM={head_dim}")
    return triton.autotune(configs=configs, key=["N_CTX", "HEAD_DIM"])(_attn_bwd_gluon)


class _attention_aiu_gluon(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale):
        # shape constraints
        HEAD_DIM_Q, HEAD_DIM_K = q.shape[-1], k.shape[-1]
        # when v is in float8_e5m2 it is transposed.
        HEAD_DIM_V = v.shape[-1]
        assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
        assert HEAD_DIM_K in {32, 64, 128, 256}
        assert q.shape == k.shape == v.shape, "self-attention requires equal q/k/v shapes"
        fp8_v = v.dtype == torch.float8_e5m2
        if fp8_v:
            if get_ppu_version() != 2:
                raise RuntimeError("Gluon fp8 FA forward requires PPU0015 (native fp8 MMA is v2-only)")
            assert q.dtype == k.dtype == torch.float8_e5m2, "fp8 attention requires e5m2 q/k"
            # fp8 V uses the baseline permute trick: logical [Z, H, N_CTX, D]
            # backed by physical [D, N_CTX] row-major (dense per batch/head).
            assert q.is_contiguous() and k.is_contiguous(), "q/k must be contiguous"
            assert v.stride(2) == 1 and v.stride(3) == q.shape[2], "fp8 v must be the transposed (permuted) layout"
            assert v.stride(0) == q.stride(0) and v.stride(1) == q.stride(1), "fp8 v batch/head strides must match q"
        else:
            assert q.dtype == k.dtype == v.dtype == torch.float16, "q/k/v must all be float16"
            assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), "q/k/v must be contiguous"
        o = torch.empty_like(q)

        stage = 3 if causal else 1
        extra_kern_args = {}

        grid = lambda args: (triton.cdiv(q.shape[2], args["BLOCK_M"]), q.shape[0] * q.shape[1], 1)
        M = torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
        get_autotuned_kernel(HEAD_DIM_K, fp8_v)[grid](
            q, k, v, sm_scale, M, o,  #
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),  #
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),  #
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),  #
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),  #
            q.shape[0], q.shape[1],  #
            N_CTX=q.shape[2],  #
            HEAD_DIM=HEAD_DIM_K,  #
            STAGE=stage,  #
            VERSION=get_ppu_version(), fp8_v=fp8_v, **extra_kern_args)

        ctx.save_for_backward(q, k, v, o, M)
        ctx.grid = grid
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM = HEAD_DIM_K
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        assert ctx.causal, "Gluon FA backward only supports causal=True"
        q, k, v, o, M = ctx.saved_tensors
        assert do.is_contiguous()
        assert q.stride() == k.stride() == v.stride() == o.stride() == do.stride()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH, N_HEAD, N_CTX = q.shape[:3]
        PRE_BLOCK = 128
        # NUM_WARPS, NUM_STAGES = 4, 5
        # BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
        BLOCK_N1, BLOCK_M2 = 128, 128
        BLK_SLICE_FACTOR = 2
        RCP_LN2 = 1.4426950408889634  # = 1.0 / ln(2)
        arg_k = k
        arg_k = arg_k * (ctx.sm_scale * RCP_LN2)
        PRE_BLOCK = 128
        assert N_CTX % PRE_BLOCK == 0
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        delta = torch.empty_like(M)
        _attn_bwd_preprocess_gluon[pre_grid](o, do, delta, BATCH, N_HEAD, N_CTX=N_CTX, BLOCK_M=PRE_BLOCK,
                                             HEAD_DIM=ctx.HEAD_DIM, num_warps=4)
        grid = (N_CTX // BLOCK_N1, 1, BATCH * N_HEAD)
        get_autotuned_bwd_kernel(ctx.HEAD_DIM)[grid](
            q, arg_k, v, ctx.sm_scale, do, dq, dk, dv, M, delta,  #
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),  #
            N_HEAD, N_CTX=N_CTX, BLOCK_N1=BLOCK_N1, BLOCK_M2=BLOCK_M2, BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,
            HEAD_DIM=ctx.HEAD_DIM, VERSION=get_ppu_version())
        return dq, dk, dv, None, None


attention_gluon = _attention_aiu_gluon.apply


@functools.lru_cache(maxsize=1)
def _triton_fa_aiu_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "06-fused-attention-aiu.py")
    spec = importlib.util.spec_from_file_location("fa_aiu_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def attention_triton():
    return _triton_fa_aiu_module().attention_aiu


@pytest.mark.parametrize("Z, H, N_CTX, HEAD_DIM", [(1, 2, 1024, 64)])
@pytest.mark.parametrize("causal", [True, False])
def test_op_fp16(Z, H, N_CTX, HEAD_DIM, causal, dtype=torch.float16):
    torch.manual_seed(20)
    q = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_())
    k = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_())
    v = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_())
    sm_scale = 0.5
    dout = torch.randn_like(q)
    # reference implementation
    M = torch.tril(torch.ones((N_CTX, N_CTX), device=DEVICE))
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    if causal:
        p[:, :, M == 0] = float("-inf")
    p = torch.softmax(p.float(), dim=-1).half()
    # p = torch.exp(p)
    ref_out = torch.matmul(p, v)
    # gluon implementation
    gluon_out = attention_gluon(q, k, v, causal, sm_scale)
    # triton implementation
    triton_out = attention_triton()(q, k, v, causal, sm_scale)
    # compare forward
    assert torch.allclose(ref_out, gluon_out, atol=1e-2, rtol=0)
    assert torch.allclose(triton_out, gluon_out, atol=1e-2, rtol=0)
    # Backward is causal-only
    if causal:
        ref_out.backward(dout)
        ref_dv, v.grad = v.grad.clone(), None
        ref_dk, k.grad = k.grad.clone(), None
        ref_dq, q.grad = q.grad.clone(), None
        gluon_out.backward(dout)
        gluon_dv, v.grad = v.grad.clone(), None
        gluon_dk, k.grad = k.grad.clone(), None
        gluon_dq, q.grad = q.grad.clone(), None
        triton_out.backward(dout)
        triton_dv, v.grad = v.grad.clone(), None
        triton_dk, k.grad = k.grad.clone(), None
        triton_dq, q.grad = q.grad.clone(), None
        # compare
        rtol = 0.0
        # Relative tolerance workaround for known hardware limitation of MI200 GPU.
        # For details see https://pytorch.org/docs/stable/notes/numerical_accuracy.html#reduced-precision-fp16-and-bf16-gemms-and-convolutions-on-amd-instinct-mi200-devices
        if torch.version.hip is not None and triton.runtime.driver.active.get_current_target().arch == "gfx90a":
            rtol = 1e-2
        assert torch.allclose(ref_dv, gluon_dv, atol=1e-2, rtol=rtol)
        assert torch.allclose(ref_dk, gluon_dk, atol=1e-2, rtol=rtol)
        assert torch.allclose(ref_dq, gluon_dq, atol=1e-2, rtol=rtol)
        # Cross-check against the Triton AIU baseline to isolate algorithm vs lowering.
        assert torch.allclose(triton_dv, gluon_dv, atol=1e-2, rtol=rtol)
        assert torch.allclose(triton_dk, gluon_dk, atol=1e-2, rtol=rtol)
        assert torch.allclose(triton_dq, gluon_dq, atol=1e-2, rtol=rtol)
    print("PASS")


@pytest.mark.parametrize("Z, H, N_CTX, HEAD_DIM", [(1, 2, 1024, 64)])
@pytest.mark.parametrize("causal", [True, False])
def test_op_fp8(Z, H, N_CTX, HEAD_DIM, causal):
    torch.manual_seed(20)
    q = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE).normal_(mean=0.0,
                                                                                         std=0.5).requires_grad_()
    k = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE).normal_(mean=0.0,
                                                                                         std=0.5).requires_grad_()
    v = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE).normal_(mean=0.0,
                                                                                         std=0.5).requires_grad_()
    sm_scale = 0.5

    q = q.to(torch.float8_e5m2)
    k = k.to(torch.float8_e5m2)
    v = v.permute(0, 1, 3, 2).contiguous()
    v = v.permute(0, 1, 3, 2)
    v = v.to(torch.float8_e5m2)

    baseline = _triton_fa_aiu_module()
    attention, attention_aiu = baseline.attention, baseline.attention_aiu
    # triton tl.load implementation
    tri_out = attention(q, k, v, causal, sm_scale).to(torch.float16)
    # triton tl.aiu_load implementation
    ref_out = attention_aiu(q, k, v, causal, sm_scale).to(torch.float16)

    # compare
    torch.testing.assert_close(ref_out, tri_out, atol=1e-2, rtol=0)
    # gluon fp8 fwd is PPU0015-only (native fp8 MMA is v2-only); on PPU0010 the
    # triton-vs-triton check above still runs.
    if torch.cuda.get_device_capability() == (8, 9):
        gluon_out = attention_gluon(q, k, v, causal, sm_scale).to(torch.float16)
        # Outputs are e5m2-quantized: different fp32 accumulation order can flip
        # values on a rounding boundary by 1 e5m2 ulp (up to 25% relative), so
        # allow one ulp instead of the bit-exact triton-vs-triton tolerance.
        torch.testing.assert_close(ref_out, gluon_out, atol=1e-2, rtol=0.25)
    print("PASS")


# test_op_fp8(1, 2, 1024, 64, True)

# %%
# Benchmark

try:
    from flash_attn.flash_attn_interface import \
        flash_attn_qkvpacked_func as flash_attn_func
    HAS_FLASH = True
except BaseException:
    HAS_FLASH = False

TORCH_HAS_FP8 = False  #hasattr(torch, 'float8_e5m2')
if torch.cuda.get_device_capability()[0] == 8 and torch.cuda.get_device_capability()[1] == 9:
    TORCH_HAS_FP8 = hasattr(torch, "float8_e5m2")
BATCH, N_HEADS, HEAD_DIM = 4, 32, 64
# vary seq length for fixed head and batch=4
configs = []
for mode in ["fwd", "bwd"]:
    for causal in [True, False]:
        if mode == "bwd" and not causal:
            continue
        has_fp8 = TORCH_HAS_FP8 and mode == "fwd"
        configs.append(
            triton.testing.Benchmark(
                x_names=["N_CTX"],
                x_vals=[2**i for i in range(10, 15)],
                line_arg="provider",
                line_vals=["triton-fp16"] + (["triton-fp8"] if has_fp8 else []) + (["flash"] if HAS_FLASH else []) +
                ["gluon-fp16"] + (["gluon-fp8"] if has_fp8 else []),
                line_names=["Triton [FP16]"] + (["Triton [FP8]"] if has_fp8 else []) +
                (["Flash-2"] if HAS_FLASH else []) + ["Gluon [FP16]"] + (["Gluon [FP8]"] if has_fp8 else []),
                styles=[("red", "-"), ("blue", "-"), ("green", "-"), ("black", "-"), ("black", "--")],
                ylabel="TFLOPS",
                plot_name=f"fused-attention-batch{BATCH}-head{N_HEADS}-d{HEAD_DIM}-{mode}-causal={causal}-gluon",
                args={
                    "H": N_HEADS,
                    "BATCH": BATCH,
                    "HEAD_DIM": HEAD_DIM,
                    "mode": mode,
                    "causal": causal,
                },
            ))


@triton.testing.perf_report(configs)
def bench_flash_attention(BATCH, H, N_CTX, HEAD_DIM, causal, mode, provider, device=DEVICE):
    assert mode in ["fwd", "bwd"]
    dtype = torch.float16
    if provider == "flash":
        qkv = torch.randn((BATCH, N_CTX, 3, H, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        fn = lambda: flash_attn_func(qkv, causal=causal)
    else:
        q = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        k = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        v = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        if mode == "fwd" and "fp8" in provider:
            q = q.to(torch.float8_e5m2)
            k = k.to(torch.float8_e5m2)
            v = v.permute(0, 1, 3, 2).contiguous()
            v = v.permute(0, 1, 3, 2)
            v = v.to(torch.float8_e5m2)
        sm_scale = 1.3
        attention = attention_triton() if "triton" in provider else attention_gluon
        fn = lambda: attention(q, k, v, causal, sm_scale)
    if mode == "bwd":
        o = fn()
        do = torch.randn_like(o)
        fn = lambda: o.backward(do, retain_graph=True)
    ms = triton.testing.do_bench(fn)
    flops_per_matmul = 2.0 * BATCH * H * N_CTX * N_CTX * HEAD_DIM
    total_flops = 2 * flops_per_matmul
    if causal:
        total_flops *= 0.5
    if mode == "bwd":
        total_flops *= 2.5  # 2.0(bwd) + 0.5(recompute)
    return total_flops * 1e-12 / (ms * 1e-3)


if __name__ == "__main__":
    bench_flash_attention.run(show_plots=True, print_data=True, save_path=".")
