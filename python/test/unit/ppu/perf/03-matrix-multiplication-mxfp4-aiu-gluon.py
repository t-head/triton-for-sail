# PPU Gluon AIU mxfp4 GEMM performance benchmark (PPU0015 only).
#
# Gluon counterpart of 03-matrix-multiplication-mxfp4-aiu.py.

import functools
import importlib.util
import os
import sys

import torch

import triton
from triton.compiler import max_shared_mem
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.ppu import ppu0010, ppu0015
from triton.experimental.gluon.language.ppu import PPUMMADistributedLayout, PPUAIUSharedLayout
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor, fp8e8m0_to_float32

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def get_ppu_version():
    capability = torch.cuda.get_device_capability()
    if capability == (8, 9):
        return 2
    raise RuntimeError(f"PPU Gluon mxfp4 GEMM requires PPU0015 (capability 8.9), got {capability}")


@gluon.constexpr_function
def get_warps_per_cta(BM, BN, num_warps, VERSION, instr_shape):
    # Mirror getWarpsPerTile in AcceleratePPUMatmul.cpp
    warps_per_cta = [1, 1]
    if VERSION == 2:
        # warpsPerTileMmaV2
        while warps_per_cta[0] * warps_per_cta[1] < num_warps:
            if (BM // 16 // warps_per_cta[0]) >= (BN // 16 // warps_per_cta[1]):
                if warps_per_cta[0] < BM // 16:
                    warps_per_cta[0] *= 2
                else:
                    warps_per_cta[1] *= 2
            else:
                warps_per_cta[1] *= 2
    elif instr_shape[-2] == 8:
        # warpsPerTileMmaV1m8
        while warps_per_cta[0] * warps_per_cta[1] < num_warps:
            if (BM // 16 // warps_per_cta[0]) >= (BN // 16 // warps_per_cta[1]):
                if warps_per_cta[0] < BM // 8:
                    warps_per_cta[0] *= 2
                else:
                    warps_per_cta[1] *= 2
            else:
                warps_per_cta[1] *= 2
    else:
        # warpsPerTileMmaV1
        reps = [(BM + 15) // 16, (BN + 15) // 16]
        while warps_per_cta[0] * warps_per_cta[1] < num_warps:
            if reps[0] > reps[1]:
                warps_per_cta[0] *= 2
                reps[0] = max(1, reps[0] // 2)
            else:
                warps_per_cta[1] *= 2
                reps[1] = max(1, reps[1] // 2)
    return warps_per_cta


@gluon.constexpr_function
def get_instr_shape(BM, BN, num_warps, VERSION):
    # Mirror PPUMmaVersionToInstrShape
    m = 16
    if VERSION == 1:
        warp = [1, 1]
        while warp[0] * warp[1] < num_warps:
            if (BM // 16 // warp[0]) >= (BN // 16 // warp[1]):
                if warp[0] < BM // 16:
                    warp[0] *= 2
                else:
                    warp[1] *= 2
            else:
                warp[1] *= 2
        if BM < 16 * warp[0] or BN < 16 * warp[1]:
            m = 8
    return [m, 16]


@gluon.constexpr_function
def pick_ppu_mma_layout(BM, BN, num_warps, VERSION):
    instr_shape = get_instr_shape(BM, BN, num_warps, VERSION)
    warps_per_cta = get_warps_per_cta(BM, BN, num_warps, VERSION, instr_shape)
    return PPUMMADistributedLayout(version=[VERSION, 0], warps_per_cta=warps_per_cta, instr_shape=instr_shape,
                                   vec_size=1 if VERSION == 1 else 2)


@gluon.constexpr_function
def get_mma_result_layout(mma_layout, BN, out_bitwidth=32):
    # pick better perf layout than `default_blocked_layout`
    wm, wn = mma_layout.warps_per_cta
    vec = 128 // out_bitwidth
    while vec >= 1:
        tpw1 = BN // (vec * wn)
        if BN % (vec * wn) == 0 and 1 <= tpw1 <= 32 and 32 % tpw1 == 0:
            return ttgl.BlockedLayout(size_per_thread=[1, vec], threads_per_warp=[32 // tpw1, tpw1],
                                      warps_per_cta=[wm, wn], order=[1, 0])
        vec //= 2
    return None


def get_ppu0015_gluon_autotune_configs():
    # (BM, BN, BK, G, num_warps, num_buffers).
    return [
        (64, 64, 128, 8, 4, 4),
        (64, 128, 128, 8, 4, 4),
        (128, 64, 128, 8, 4, 4),
        (128, 128, 128, 8, 4, 4),
        (128, 128, 128, 32, 8, 5),
        (128, 256, 128, 32, 8, 4),
        (128, 256, 128, 64, 8, 4),
        (128, 256, 128, 128, 8, 4),
        (256, 128, 128, 32, 8, 4),
        (256, 128, 128, 64, 8, 4),
        (128, 128, 256, 32, 8, 3),
        (256, 256, 128, 32, 8, 4),
        (128, 256, 256, 32, 8, 4),
        (256, 256, 256, 8, 8, 2),
    ]


def get_gluon_configs():
    version = get_ppu_version()
    smem_budget = max_shared_mem(triton.runtime.driver.active.get_current_device())
    configs = []
    for (BM, BN, BK, G, num_warps, num_buffers) in get_ppu0015_gluon_autotune_configs():
        BKP = BK // 2
        if BKP < 32:  # mma_scaled requires packed K >= 32
            continue
        if BK // 32 < 4:  # cp.async scale transfer must be >= 4 bytes (SK = BK//32)
            continue
        mma_layout = pick_ppu_mma_layout(BM, BN, num_warps, version)
        if get_mma_result_layout(mma_layout, BN, 32) is None:
            continue
        try:
            PPUAIUSharedLayout.get_default_for(num_warps, [BM, BKP], 8, version_major=version)
            PPUAIUSharedLayout.get_default_for(num_warps, [BKP, BN], 8, version_major=version, order=[0, 1])
        except (ValueError, AssertionError):
            continue
        if num_buffers * (BKP + BK // 32) * (BM + BN) > smem_budget:
            continue
        kwargs = {
            'BLOCK_SIZE_M': BM, 'BLOCK_SIZE_N': BN, 'BLOCK_SIZE_K': BK, 'GROUP_SIZE_M': G, 'num_buffers': num_buffers
        }
        configs.append(triton.Config(kwargs, num_warps=num_warps))
    return configs


@gluon.jit
def issue_loads(copy_idx, a_smem, b_smem, as_smem, bs_smem, a_ptr, b_ptr, as_ptr, bs_ptr, off_m, off_n, M, N, K,
                stride_scale, BLOCK_SIZE_M: ttgl.constexpr, BLOCK_SIZE_N: ttgl.constexpr, BLOCK_SIZE_K: ttgl.constexpr,
                num_buffers: ttgl.constexpr, num_warps: ttgl.constexpr):
    buf = copy_idx % num_buffers
    kp = copy_idx * (BLOCK_SIZE_K // 2)
    ppu0010.aiu.aiu_load(a_smem.index(buf), a_ptr, [off_m, kp], [M, K // 2])
    ppu0010.aiu.aiu_load(b_smem.index(buf), b_ptr, [kp, off_n], [K // 2, N])
    # Scales ride the SAME async ring as A/B (cp.async via async_load, not aiu_load)
    SK: ttgl.constexpr = BLOCK_SIZE_K // 32
    scale_lay: ttgl.constexpr = ttgl.BlockedLayout(size_per_thread=[1, SK], threads_per_warp=[32, 1],
                                                   warps_per_cta=[num_warps, 1], order=[1, 0])
    offs_sk = copy_idx * SK + ttgl.arange(0, SK, layout=ttgl.SliceLayout(0, scale_lay))[None, :]
    offs_sm = off_m + ttgl.arange(0, BLOCK_SIZE_M, layout=ttgl.SliceLayout(1, scale_lay))[:, None]
    offs_sn = off_n + ttgl.arange(0, BLOCK_SIZE_N, layout=ttgl.SliceLayout(1, scale_lay))[:, None]
    ppu0010.async_copy.async_load(as_smem.index(buf), as_ptr + offs_sm * stride_scale + offs_sk, mask=offs_sm < M)
    ppu0010.async_copy.async_load(bs_smem.index(buf), bs_ptr + offs_sn * stride_scale + offs_sk, mask=offs_sn < N)
    ppu0010.async_copy.commit_group()
    return copy_idx + 1


@gluon.jit
def perform_mma_scaled(read_idx, a_smem, b_smem, as_smem, bs_smem, acc, mma_layout: ttgl.constexpr,
                       BLOCK_SIZE_M: ttgl.constexpr, BLOCK_SIZE_N: ttgl.constexpr, BLOCK_SIZE_K: ttgl.constexpr,
                       num_buffers: ttgl.constexpr, num_warps: ttgl.constexpr):
    # kWidth = 32 / element bitwidth; packed fp4 lives in uint8 -> 32 // 8 = 4.
    a_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=4)
    b_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=4)
    buf = read_idx % num_buffers
    a = a_smem.index(buf).load(a_op_lay)
    b = b_smem.index(buf).load(b_op_lay)
    # Scales come from the async ring smem (already prefetched)
    SK: ttgl.constexpr = BLOCK_SIZE_K // 32
    scale_lay: ttgl.constexpr = ttgl.BlockedLayout(size_per_thread=[1, SK], threads_per_warp=[32, 1],
                                                   warps_per_cta=[num_warps, 1], order=[1, 0])
    a_scale = as_smem.index(buf).load(scale_lay)
    b_scale = bs_smem.index(buf).load(scale_lay)
    acc = ppu0015.mma_scaled(a, a_scale, "e2m1", b, b_scale, "e2m1", acc)
    return read_idx + 1, acc


@gluon.jit
def matmul_pipelined_kernel(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, M, N, K: ttgl.constexpr, stride_scale,
                            BLOCK_SIZE_M: ttgl.constexpr, BLOCK_SIZE_N: ttgl.constexpr, BLOCK_SIZE_K: ttgl.constexpr,
                            GROUP_SIZE_M: ttgl.constexpr, num_buffers: ttgl.constexpr, num_warps: ttgl.constexpr):
    pid = ttgl.program_id(0)
    num_pid_m = ttgl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = ttgl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    off_m = (pid_m * BLOCK_SIZE_M) % M
    off_n = (pid_n * BLOCK_SIZE_N) % N

    BKP: ttgl.constexpr = BLOCK_SIZE_K // 2
    ttgl.static_assert(BKP >= 32, "mma_scaled requires packed K >= 32")
    ttgl.static_assert(K % BLOCK_SIZE_K == 0, "mxfp4 gluon GEMM requires K divisible by BLOCK_SIZE_K")
    aiu_a: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_SIZE_M, BKP], 8, version_major=2)
    aiu_b: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BKP, BLOCK_SIZE_N], 8, version_major=2,
                                                               order=[0, 1])
    mma_layout: ttgl.constexpr = pick_ppu_mma_layout(BLOCK_SIZE_M, BLOCK_SIZE_N, num_warps, 2)
    ttgl.static_assert(mma_layout.warps_per_cta[0] * mma_layout.warps_per_cta[1] == num_warps)
    ttgl.static_assert(num_buffers >= 2, "expected at least 2 buffers")

    a_smem = ttgl.allocate_shared_memory(ttgl.uint8, [num_buffers, BLOCK_SIZE_M, BKP], aiu_a)
    b_smem = ttgl.allocate_shared_memory(ttgl.uint8, [num_buffers, BKP, BLOCK_SIZE_N], aiu_b)
    SK: ttgl.constexpr = BLOCK_SIZE_K // 32
    scale_smem_lay: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=SK, per_phase=1, max_phase=1, order=[1, 0])
    as_smem = ttgl.allocate_shared_memory(ttgl.uint8, [num_buffers, BLOCK_SIZE_M, SK], scale_smem_lay)
    bs_smem = ttgl.allocate_shared_memory(ttgl.uint8, [num_buffers, BLOCK_SIZE_N, SK], scale_smem_lay)
    acc = ttgl.full([BLOCK_SIZE_M, BLOCK_SIZE_N], 0.0, ttgl.float32, layout=mma_layout)

    # Explicit NB-buffer software pipeline
    num_k_tiles: ttgl.constexpr = K // BLOCK_SIZE_K
    prefetch: ttgl.constexpr = min(num_buffers - 1, num_k_tiles)
    copy_idx = 0
    read_idx = 0
    for _ in ttgl.static_range(prefetch):
        copy_idx = issue_loads(copy_idx, a_smem, b_smem, as_smem, bs_smem, a_ptr, b_ptr, as_ptr, bs_ptr, off_m, off_n,
                               M, N, K, stride_scale, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_buffers, num_warps)
    for _ in range(num_k_tiles - prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1)
        read_idx, acc = perform_mma_scaled(read_idx, a_smem, b_smem, as_smem, bs_smem, acc, mma_layout, BLOCK_SIZE_M,
                                           BLOCK_SIZE_N, BLOCK_SIZE_K, num_buffers, num_warps)
        copy_idx = issue_loads(copy_idx, a_smem, b_smem, as_smem, bs_smem, a_ptr, b_ptr, as_ptr, bs_ptr, off_m, off_n,
                               M, N, K, stride_scale, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_buffers, num_warps)
    for i in ttgl.static_range(prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1 - i)
        read_idx, acc = perform_mma_scaled(read_idx, a_smem, b_smem, as_smem, bs_smem, acc, mma_layout, BLOCK_SIZE_M,
                                           BLOCK_SIZE_N, BLOCK_SIZE_K, num_buffers, num_warps)

    out_lay: ttgl.constexpr = get_mma_result_layout(mma_layout, BLOCK_SIZE_N, 32)
    ttgl.static_assert(out_lay is not None)
    ret = ttgl.convert_layout(acc, out_lay)
    offs_m = pid_m * BLOCK_SIZE_M + ttgl.arange(0, BLOCK_SIZE_M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
    offs_n = pid_n * BLOCK_SIZE_N + ttgl.arange(0, BLOCK_SIZE_N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
    mask = (offs_m < M) & (offs_n < N)
    ttgl.store(c_ptr + offs_m * N + offs_n, ret, mask=mask)


# Gluon supports autotune.
matmul_kernel = triton.autotune(configs=get_gluon_configs(), key=['M', 'N', 'K'])(matmul_pipelined_kernel)


def matmul(a, b, a_scale, b_scale, M, N, K, out=None):
    assert a.shape == (M, K // 2), "packed A must have shape (M, K//2)"
    assert b.shape == (K // 2, N), "packed B must have shape (K//2, N)"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    # aiu_b uses order=[0,1]: packed B must be K-major (the example's .T input).
    assert b.stride(0) == 1 and b.stride(1) == K // 2, "Packed B must be K-major (pass packed_B.T)"
    # The kernel indexes both scales with a_scale.stride(0) and unit column stride.
    assert a_scale.shape == (M, K // 32) and b_scale.shape == (N, K // 32), \
        "scales must have shapes (M, K//32) and (N, K//32)"
    assert a_scale.stride(1) == 1 and b_scale.stride(1) == 1, "scales must have unit column stride"
    assert a_scale.stride(0) == b_scale.stride(0), "a/b scales must share the same row stride"
    # The kernel stores with row * N + col, so out must be contiguous (M, N).
    assert out is None or (out.shape == (M, N) and out.is_contiguous()), \
        "out must be contiguous with shape (M, N)"
    c = out if out is not None else torch.empty((M, N), device=a.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )
    matmul_kernel[grid](a, b, c, a_scale, b_scale, M, N, K, a_scale.stride(0))
    return c


@functools.lru_cache(maxsize=1)
def _baseline_matmul_aiu():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03-matrix-multiplication-mxfp4-aiu.py")
    spec = importlib.util.spec_from_file_location("mxfp4_matmul_aiu_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    # --reshape false: the baseline must use the 2D-scale kernel variant to match gluon's input layout.
    argv = sys.argv
    sys.argv = [path, "--test", "false", "--reshape", "false"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod.matmul


# %%
# Unit Test

M, N, K = 512, 512, 512
VEC_SIZE = 32
torch.manual_seed(42)
a_mxfp4 = MXFP4Tensor(size=(M, K), device=DEVICE).random()
a = a_mxfp4.to_packed_tensor(dim=1)
b_mxfp4 = MXFP4Tensor(size=(N, K), device=DEVICE).random()
b = b_mxfp4.to_packed_tensor(dim=1).T
a_scale = MXScaleTensor(torch.rand(M, K // VEC_SIZE, device=DEVICE)).data
b_scale = MXScaleTensor(torch.rand(N, K // VEC_SIZE, device=DEVICE)).data

a_scale_ref = fp8e8m0_to_float32(a_scale).repeat_interleave(VEC_SIZE, dim=1)[:M, :K]
b_scale_ref = fp8e8m0_to_float32(b_scale).repeat_interleave(VEC_SIZE, dim=1).T.contiguous()[:K, :N]
torch_output = torch.matmul(a_mxfp4.to(torch.float32) * a_scale_ref, b_mxfp4.to(torch.float32).T * b_scale_ref)
gluon_output = matmul(a, b, a_scale, b_scale, M, N, K)
print(f"gluon_output_with_mxfp4_inputs={gluon_output}")
print(f"torch_output_with_mxfp4_inputs={torch_output}")
if torch.allclose(gluon_output, torch_output, atol=1e-2, rtol=2e-2):
    print("✅ Gluon and Torch match")
else:
    print("❌ Gluon and Torch differ")

# %%
# Benchmark

configs = [
    triton.testing.Benchmark(
        x_names=["M", "N", "K"],
        x_vals=[512 * i for i in range(1, 23)],
        line_arg="provider",
        line_vals=["triton", "gluon"],
        line_names=["Triton", "Gluon"],
        styles=[("red", "-"), ("green", "-")],
        ylabel="TFLOPS",
        plot_name="matmul-performance-mxfp4-aiu-gluon",
        args={},
    )
]


@triton.testing.perf_report(configs)
def benchmark(M, N, K, provider):
    VEC_SIZE = 32
    a_mxfp4 = MXFP4Tensor(size=(M, K), device=DEVICE).random()
    a = a_mxfp4.to_packed_tensor(dim=1)
    b_mxfp4 = MXFP4Tensor(size=(N, K), device=DEVICE).random()
    b = b_mxfp4.to_packed_tensor(dim=1).T
    a_scale = MXScaleTensor(torch.rand(M, K // VEC_SIZE, device=DEVICE)).data
    b_scale = MXScaleTensor(torch.rand(N, K // VEC_SIZE, device=DEVICE)).data
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'triton':
        output = a.new_empty((M, N), dtype=torch.float32)
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: _baseline_matmul_aiu()(a, b, output, M, N, K, a_scale, b_scale, VEC_SIZE, True),
            quantiles=quantiles)
    else:
        output = a.new_empty((M, N), dtype=torch.float32)
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: matmul(a, b, a_scale, b_scale, M, N, K, out=output),
                                                     quantiles=quantiles)
    perf = lambda ms: 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return perf(ms), perf(max_ms), perf(min_ms)


if __name__ == "__main__":
    benchmark.run(show_plots=True, print_data=True, save_path=".")
