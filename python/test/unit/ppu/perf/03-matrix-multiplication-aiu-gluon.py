# PPU Gluon AIU GEMM performance benchmark (PPU0010/PPU0015).
#
# Gluon counterpart of 03-matrix-multiplication-aiu.py.

import functools
import importlib.util
import os

import torch

import triton
from triton._internal_testing import is_ppu
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.ppu import ppu0010, ppu0015
from triton.experimental.gluon.language.ppu import PPUMMADistributedLayout, PPUAIUSharedLayout

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def get_ppu_version():
    capability = torch.cuda.get_device_capability()
    if capability == (8, 0):
        return 1
    if capability == (8, 9):
        return 2
    raise RuntimeError(f"PPU AIU GEMM requires PPU0010/0015, got capability {capability}")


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
def get_mma_result_layout(mma_layout, BN):
    # pick better perf layout than `default_blocked_layout`
    wm, wn = mma_layout.warps_per_cta
    vec = 8
    while vec >= 1:
        tpw1 = BN // (vec * wn)
        if BN % (vec * wn) == 0 and 1 <= tpw1 <= 32 and 32 % tpw1 == 0:
            return ttgl.BlockedLayout(size_per_thread=[1, vec], threads_per_warp=[32 // tpw1, tpw1],
                                      warps_per_cta=[wm, wn], order=[1, 0])
        vec //= 2
    return None


def get_ppu0010_gluon_autotune_configs():
    # (BM, BN, BK, G, num_warps, num_buffers).
    return [
        (32, 128, 64, 8, 4, 4),
        (32, 64, 128, 16, 4, 4),
        (32, 64, 128, 2, 4, 3),
        (32, 64, 64, 16, 2, 4),
        (64, 64, 64, 8, 4, 4),
        (128, 64, 64, 4, 4, 3),
        (64, 128, 64, 8, 4, 4),
        (64, 256, 32, 1, 8, 4),
        (128, 128, 64, 8, 8, 3),
        (64, 128, 32, 8, 2, 3),
        (128, 128, 32, 8, 4, 4),
        (128, 128, 32, 2, 8, 3),
        (256, 128, 32, 2, 8, 4),
        (128, 256, 32, 8, 8, 4),
        (128, 256, 32, 4, 8, 4),
    ]


def get_ppu0015_gluon_autotune_configs():
    # (BM, BN, BK, G, num_warps, num_buffers)
    return [
        (32, 64, 128, 8, 4, 4),
        (64, 64, 64, 16, 4, 5),
        (64, 64, 64, 8, 4, 4),
        (64, 128, 64, 8, 4, 4),
        (128, 128, 64, 8, 8, 4),
        (128, 128, 32, 8, 4, 4),
        (128, 128, 32, 8, 8, 4),
        (128, 128, 32, 8, 4, 5),
        (64, 256, 32, 2, 8, 4),
        (64, 256, 32, 4, 8, 4),
        (256, 128, 32, 4, 8, 4),
        (256, 128, 32, 2, 8, 5),
        (128, 256, 32, 8, 8, 5),
        (128, 256, 32, 8, 8, 4),
        (128, 256, 32, 16, 8, 4),
        (128, 256, 32, 4, 8, 4),
    ]


def get_gluon_configs():
    version = get_ppu_version()
    tune_configs = get_ppu0015_gluon_autotune_configs() if version == 2 else get_ppu0010_gluon_autotune_configs()
    configs = []
    for (BM, BN, BK, G, num_warps, num_buffers) in tune_configs:
        mma_layout = pick_ppu_mma_layout(BM, BN, num_warps, version)
        if get_mma_result_layout(mma_layout, BN) is None:
            continue
        try:
            PPUAIUSharedLayout.get_default_for(num_warps, [BM, BK], 16, version_major=version)
            PPUAIUSharedLayout.get_default_for(num_warps, [BK, BN], 16, version_major=version)
        except (ValueError, AssertionError):
            continue
        kwargs = {
            'BLOCK_SIZE_M': BM, 'BLOCK_SIZE_N': BN, 'BLOCK_SIZE_K': BK, 'GROUP_SIZE_M': G, 'num_buffers': num_buffers
        }
        configs.append(triton.Config(kwargs, num_warps=num_warps))
    return configs


@gluon.jit
def issue_loads(copy_idx, a_smem, b_smem, a_ptr, b_ptr, off_m, off_n, M, N, K, BLOCK_SIZE_K: ttgl.constexpr,
                num_buffers: ttgl.constexpr):
    k = copy_idx * BLOCK_SIZE_K
    ppu0010.aiu.aiu_load(a_smem.index(copy_idx % num_buffers), a_ptr, [off_m, k], [M, K])
    ppu0010.aiu.aiu_load(b_smem.index(copy_idx % num_buffers), b_ptr, [k, off_n], [K, N])
    ppu0010.async_copy.commit_group()
    return copy_idx + 1


@gluon.jit
def perform_mma(read_idx, a_smem, b_smem, acc, mma_layout: ttgl.constexpr, num_buffers: ttgl.constexpr,
                VERSION: ttgl.constexpr):
    a_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0,
                                                     k_width=32 // a_smem.dtype.primitive_bitwidth)
    b_op_lay: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1,
                                                     k_width=32 // a_smem.dtype.primitive_bitwidth)
    a = a_smem.index(read_idx % num_buffers).load(a_op_lay)
    b = b_smem.index(read_idx % num_buffers).load(b_op_lay)
    if VERSION == 1:
        acc = ppu0010.mma_v1(a, b, acc)
    else:
        acc = ppu0015.mma_v2(a, b, acc)
    return read_idx + 1, acc


@gluon.jit
def matmul_pipelined_kernel(a_ptr, b_ptr, c_ptr, M, N, K: ttgl.constexpr, BLOCK_SIZE_M: ttgl.constexpr,
                            BLOCK_SIZE_N: ttgl.constexpr, BLOCK_SIZE_K: ttgl.constexpr, GROUP_SIZE_M: ttgl.constexpr,
                            num_buffers: ttgl.constexpr, num_warps: ttgl.constexpr, VERSION: ttgl.constexpr,
                            ACTIVATION: ttgl.constexpr):
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    # See above `L2 Cache Optimizations` section for details.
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

    aiu_a: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_SIZE_M, BLOCK_SIZE_K], 16,
                                                               version_major=VERSION)
    aiu_b: ttgl.constexpr = PPUAIUSharedLayout.get_default_for(num_warps, [BLOCK_SIZE_K, BLOCK_SIZE_N], 16,
                                                               version_major=VERSION)
    mma_layout: ttgl.constexpr = pick_ppu_mma_layout(BLOCK_SIZE_M, BLOCK_SIZE_N, num_warps, VERSION)
    ttgl.static_assert(mma_layout.warps_per_cta[0] * mma_layout.warps_per_cta[1] == num_warps)
    ttgl.static_assert(num_buffers >= 2, "expected at least 2 buffers")

    a_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, BLOCK_SIZE_M, BLOCK_SIZE_K], aiu_a)
    b_smem = ttgl.allocate_shared_memory(ttgl.float16, [num_buffers, BLOCK_SIZE_K, BLOCK_SIZE_N], aiu_b)
    acc = ttgl.full([BLOCK_SIZE_M, BLOCK_SIZE_N], 0.0, ttgl.float32, layout=mma_layout)

    # Explicit NB-buffer software pipeline.
    num_k_tiles: ttgl.constexpr = ttgl.cdiv(K, BLOCK_SIZE_K)
    prefetch: ttgl.constexpr = min(num_buffers - 1, num_k_tiles)
    copy_idx = 0
    read_idx = 0
    for _ in ttgl.static_range(prefetch):
        copy_idx = issue_loads(copy_idx, a_smem, b_smem, a_ptr, b_ptr, off_m, off_n, M, N, K, BLOCK_SIZE_K, num_buffers)
    for _ in range(num_k_tiles - prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1)
        read_idx, acc = perform_mma(read_idx, a_smem, b_smem, acc, mma_layout, num_buffers, VERSION)
        copy_idx = issue_loads(copy_idx, a_smem, b_smem, a_ptr, b_ptr, off_m, off_n, M, N, K, BLOCK_SIZE_K, num_buffers)
    for i in ttgl.static_range(prefetch):
        ppu0010.async_copy.wait_group(prefetch - 1 - i)
        read_idx, acc = perform_mma(read_idx, a_smem, b_smem, acc, mma_layout, num_buffers, VERSION)

    # You can fuse arbitrary activation functions here
    # while the accumulator is still in FP32!
    if ACTIVATION == "leaky_relu":
        acc = leaky_relu(acc)
    out_lay: ttgl.constexpr = get_mma_result_layout(mma_layout, BLOCK_SIZE_N)
    ttgl.static_assert(out_lay is not None)
    ret = ttgl.convert_layout(acc, out_lay).to(ttgl.float16)
    offs_m = pid_m * BLOCK_SIZE_M + ttgl.arange(0, BLOCK_SIZE_M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
    offs_n = pid_n * BLOCK_SIZE_N + ttgl.arange(0, BLOCK_SIZE_N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
    mask = (offs_m < M) & (offs_n < N)
    ttgl.store(c_ptr + offs_m * N + offs_n, ret, mask=mask)


# We can fuse `leaky_relu` by providing it as an `ACTIVATION` meta-parameter in `matmul_kernel`.
@gluon.jit
def leaky_relu(x):
    return ttgl.where(x >= 0, x, 0.01 * x)


# Gluon supports autotune.
matmul_kernel = triton.autotune(configs=get_gluon_configs(), key=['M', 'N', 'K'])(matmul_pipelined_kernel)

# %%
# We can now create a convenience wrapper function that only takes two input tensors,
# and (1) checks any shape constraint; (2) allocates the output; (3) launches the above kernel.


def matmul_pipelined(a, b, activation=""):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == torch.float16 and b.dtype == torch.float16, "Only float16 inputs are supported"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    assert b.is_contiguous(), "Matrix B must be contiguous"
    M, K = a.shape
    K, N = b.shape
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    # 1D launch kernel where each block gets its own program.
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )
    matmul_kernel[grid](a, b, c, M, N, K, VERSION=get_ppu_version(), ACTIVATION=activation)
    return c


@functools.lru_cache(maxsize=1)
def _baseline_matmul_aiu():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03-matrix-multiplication-aiu.py")
    spec = importlib.util.spec_from_file_location("matmul_aiu_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.matmul


# %%
# Unit Test
# ---------
#
# We can test our custom matrix multiplication operation against a native torch implementation (i.e., cuBLAS).

torch.manual_seed(0)
a = torch.randn((512, 512), device=DEVICE, dtype=torch.float16)
b = torch.randn((512, 512), device=DEVICE, dtype=torch.float16)
gluon_output = matmul_pipelined(a, b)
torch_output = torch.matmul(a, b)
print(f"gluon_output_with_fp16_inputs={gluon_output}")
print(f"torch_output_with_fp16_inputs={torch_output}")
if torch.allclose(gluon_output, torch_output, atol=1e-2, rtol=0):
    print("✅ Gluon and Torch match")
else:
    print("❌ Gluon and Torch differ")

TORCH_HAS_FP8 = False  #hasattr(torch, "float8_e5m2")
if TORCH_HAS_FP8 and is_ppu():
    torch.manual_seed(0)
    a = torch.randn((512, 512), device=DEVICE, dtype=torch.float16)
    b = torch.randn((512, 512), device=DEVICE, dtype=torch.float16)
    a = a.to(torch.float8_e5m2)
    # pre-transpose b for efficiency.
    b = b.T
    b = b.to(torch.float8_e5m2)
    gluon_output = matmul_pipelined(a, b)
    torch_output = torch.matmul(a.to(torch.float16), b.to(torch.float16))
    print(f"gluon_output_with_fp8_inputs={gluon_output}")
    print(f"torch_output_with_fp8_inputs={torch_output}")
    if torch.allclose(gluon_output, torch_output, atol=0.125, rtol=0):
        print("✅ Gluon and Torch match")
    else:
        print("❌ Gluon and Torch differ")

# %%
# Benchmark
# ---------
#
# Square Matrix Performance
# ~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# We can now compare the performance of our kernel against that of cuBLAS. Here we focus on square matrices,
# but feel free to arrange this script as you wish to benchmark any other matrix shape.

ref_lib = 'cuBLAS'

configs = []
for fp8_inputs in [False, True]:
    if fp8_inputs and (not TORCH_HAS_FP8 or not is_ppu()):
        continue
    configs.append(
        triton.testing.Benchmark(
            x_names=["M", "N", "K"],  # Argument names to use as an x-axis for the plot
            x_vals=[128 * i for i in range(2, 33)],  # Different possible values for `x_name`
            line_arg="provider",  # Argument name whose value corresponds to a different line in the plot
            # Possible values for `line_arg`
            # Don't compare to cublas for fp8 cases as torch.matmul doesn't support fp8 at the moment.
            line_vals=["gluon"] if fp8_inputs else [ref_lib.lower(), "triton", "gluon"],  # Label name for the lines
            line_names=["Gluon"] if fp8_inputs else [ref_lib, "Triton", "Gluon"],  # Line styles
            styles=[("green", "-"), ("red", "-"), ("blue", "-")],
            ylabel="TFLOPS",  # Label name for the y-axis
            plot_name="matmul-performance-aiu-gluon-" +
            ("fp16" if not fp8_inputs else "fp8"),  # Name for the plot, used also as a file name for saving the plot.
            args={"fp8_inputs": fp8_inputs},
        ))


@triton.testing.perf_report(configs)
def benchmark(M, N, K, provider, fp8_inputs):
    a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
    b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
    if TORCH_HAS_FP8 and fp8_inputs:
        a = a.to(torch.float8_e5m2)
        b = b.T
        b = b.to(torch.float8_e5m2)
    quantiles = [0.5, 0.2, 0.8]
    if provider == ref_lib.lower():
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.matmul(a, b), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: _baseline_matmul_aiu()(a, b), quantiles=quantiles)
    if provider == 'gluon':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: matmul_pipelined(a, b), quantiles=quantiles)
    perf = lambda ms: 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return perf(ms), perf(max_ms), perf(min_ms)


if __name__ == "__main__":
    benchmark.run(show_plots=True, print_data=True, save_path=".")
