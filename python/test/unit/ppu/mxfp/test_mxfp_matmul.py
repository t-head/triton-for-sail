import math
import pytest
import torch
import triton
import triton.language as tl
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
from triton._internal_testing import is_cuda, is_ppu


@triton.jit
def block_scale_mxfp_matmul(  #
        a_ptr, b_ptr, output_ptr,  #
        a_scale, b_scale,  #
        M, N, K,  #
        stride_sk, stride_sb, stride_sc, stride_sd: tl.constexpr,  # Need tl.constexpr to pipeline scale load. Why?
        stride_am, stride_ak,  #
        stride_bk, stride_bn,  #
        stride_cm, stride_cn,  #
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  #
        NUM_STAGES: tl.constexpr, USE_2D_SCALE_LOAD: tl.constexpr):
    ## This kernel assumes a_scale and b_scale are coming in with shapes
    ## [BLOCK_M(or N) // 128, BLOCK_K // 128, 32, 4, 4] for optimial performance
    ## on nvidia sm100+ HW
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    BLOCK_K_PACKED: tl.constexpr = BLOCK_K // 2
    offs_k = tl.arange(0, BLOCK_K_PACKED)

    offs_sm = (pid_m * (BLOCK_M // 128) + tl.arange(0, BLOCK_M // 128))
    offs_sn = (pid_n * (BLOCK_N // 128) + tl.arange(0, BLOCK_N // 128))

    if USE_2D_SCALE_LOAD:
        offs_inner = tl.arange(0, (BLOCK_K // 128) * 32 * 4 * 4)
        a_scale_ptr = a_scale + offs_sm[:, None] * stride_sk + offs_inner[None, :]
        b_scale_ptr = b_scale + offs_sn[:, None] * stride_sk + offs_inner[None, :]
    else:
        offs_sk = tl.arange(0, (BLOCK_K // 128))
        offs_sc = tl.arange(0, 32)
        offs_sd = tl.arange(0, 4)
        a_scale_ptr = a_scale + (offs_sm[:, None, None, None, None] * stride_sk + offs_sk[None, :, None, None, None] *
                                 stride_sb + offs_sc[None, None, :, None, None] * stride_sc +
                                 offs_sd[None, None, None, :, None] * stride_sd + offs_sd[None, None, None, None, :])
        b_scale_ptr = b_scale + (offs_sn[:, None, None, None, None] * stride_sk + offs_sk[None, :, None, None, None] *
                                 stride_sb + offs_sc[None, None, :, None, None] * stride_sc +
                                 offs_sd[None, None, None, :, None] * stride_sd + offs_sd[None, None, None, None, :])

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=output_ptr.dtype.element_ty)
    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        scale_a = tl.load(a_scale_ptr)
        scale_b = tl.load(b_scale_ptr)

        if USE_2D_SCALE_LOAD:
            scale_a = scale_a.reshape(BLOCK_M // 128, BLOCK_K // 128, 32, 4, 4)
            scale_b = scale_b.reshape(BLOCK_N // 128, BLOCK_K // 128, 32, 4, 4)

        # Scales are coming in for optimial performance, but we reshape here for
        # the canonical inputs to dot_scaled
        # These reshapes and transposes will be optimized away during lowering
        scale_a = scale_a.trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // 32)
        scale_b = scale_b.trans(0, 3, 2, 1, 4).reshape(BLOCK_N, BLOCK_K // 32)
        accumulator = tl.dot_scaled(a, scale_a, "e2m1", b, scale_b, "e2m1", accumulator)

        a_ptrs += BLOCK_K_PACKED * stride_ak
        b_ptrs += BLOCK_K_PACKED * stride_bk
        a_scale_ptr += BLOCK_K // 128 * stride_sb
        b_scale_ptr += BLOCK_K // 128 * stride_sb
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    output_ptrs = output_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(output_ptrs, accumulator, mask=c_mask)

def fp8e8m0_to_float32(scale):
    scale = scale.view(torch.uint8)
    scale = scale.to(torch.int32)
    scale = scale << 23
    scale = scale.view(torch.float32)
    return scale

@pytest.mark.parametrize("M, N, K", [(1024, 512, 256), (998, 111, 512), (63, 128, 512)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(128, 128, 128), (256, 128, 128), (128, 256, 128),
                                                       (128, 128, 256), (128, 256, 256)])
@pytest.mark.parametrize("NUM_STAGES", [1, 2, 4])
@pytest.mark.parametrize("USE_2D_SCALE_LOAD", [False, True])
@pytest.mark.skipif(not (is_ppu() and torch.cuda.get_device_capability() == (8, 9)), reason="Requires PPU0015")
def test_blocked_scale_mxfp4(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, NUM_STAGES, USE_2D_SCALE_LOAD, device):
    if BLOCK_N == 256 and BLOCK_K == 256:
        NUM_STAGES = min(NUM_STAGES, 2)
    elif BLOCK_K == 256:
        NUM_STAGES = min(NUM_STAGES, 3)

    torch.manual_seed(42)
    NUM_STAGES = 1
    VEC_SIZE = 32
    torch.manual_seed(42)
    packing_dim = 1
    scale_type = "float8_e8m0fnu"
    a_mxfp4 = MXFP4Tensor(size=(M, K), device=device).random()
    a = a_mxfp4.to_packed_tensor(dim=packing_dim)
    b_mxfp4 = MXFP4Tensor(size=(N, K), device=device).random()
    b = b_mxfp4.to_packed_tensor(dim=packing_dim).T
    b_ref = b_mxfp4.to(torch.float32).T
    a_size = (M, (K + VEC_SIZE - 1) // VEC_SIZE)
    b_size = (N, (K + VEC_SIZE - 1) // VEC_SIZE)

    dtype_src_str = "float8e5"
    dtype_dst_str = "float32"
    ceildiv = lambda a, b: math.ceil(a / b)
    a_size = (ceildiv(M, 128), ceildiv(K, 128), 32, 4, 4)
    b_size = (ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4)
    a_scale = torch.rand(a_size, device=device)
    b_scale = torch.rand(b_size, device=device)
    a_scale_ref = MXScaleTensor(a_scale)
    b_scale_ref = MXScaleTensor(b_scale)
    a_scale = a_scale_ref.data
    b_scale = b_scale_ref.data

    dtype_dst = getattr(torch, dtype_dst_str)
    output = torch.empty((M, N), dtype=dtype_dst, device=device)
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    out = block_scale_mxfp_matmul[grid](a, b, output, a_scale, b_scale, M, N, K, a_scale.stride(0), a_scale.stride(1),
                                        a_scale.stride(2), a_scale.stride(3), a.stride(0), a.stride(1), b.stride(0),
                                        b.stride(1), output.stride(0), output.stride(1), BLOCK_M, BLOCK_N, BLOCK_K,
                                        NUM_STAGES=NUM_STAGES, USE_2D_SCALE_LOAD=USE_2D_SCALE_LOAD)

    def flatten_scale(scale):
        num_chunk_m, num_chunk_k, _, _, _ = scale.shape
        return scale.permute(0, 3, 2, 1, 4).reshape(num_chunk_m * 128, num_chunk_k * 4).contiguous()

    a_scale_f32 = flatten_scale(fp8e8m0_to_float32(a_scale))[:M]
    b_scale_f32 = flatten_scale(fp8e8m0_to_float32(b_scale))[:N]
    a_scale_f32 = a_scale_f32.repeat_interleave(32, dim=1)
    b_scale_f32 = b_scale_f32.repeat_interleave(32, dim=1)

    # b_scales are always col major
    b_scale_f32 = b_scale_f32.T.contiguous()

    a = a_mxfp4.to(torch.float32) * a_scale_f32
    b = b_mxfp4.to(torch.float32).T * b_scale_f32
    ref_out = torch.matmul(a, b).to(torch.float32)
    output = output.to(torch.float32)
    atol = 0.01
    rtol = 0.02
    torch.testing.assert_close(ref_out, output, atol=atol, rtol=rtol)


@triton.jit
def block_scale_fp4_flat(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, N: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr,
                         NUM_STAGES: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    ks = tl.arange(0, BLOCK_K // 2)
    sk = tl.arange(0, BLOCK_K // 32)
    acc = tl.zeros((64, 64), tl.float32)
    for k in tl.range(0, K // BLOCK_K, num_stages=NUM_STAGES):
        a = tl.load(a_ptr + rows[:, None] * (K // 2) + k * (BLOCK_K // 2) + ks[None, :])
        b = tl.load(b_ptr + cols[None, :] * (K // 2) + k * (BLOCK_K // 2) + ks[:, None])
        a_scale = tl.load(as_ptr + rows[:, None] * (K // 32) + k * (BLOCK_K // 32) + sk[None, :])
        b_scale = tl.load(bs_ptr + cols[:, None] * (K // 32) + k * (BLOCK_K // 32) + sk[None, :])
        acc = tl.dot_scaled(a, a_scale, "e2m1", b, b_scale, "e2m1", acc)
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc)


@pytest.mark.parametrize("BLOCK_K", [32, 64, 128, 512])
@pytest.mark.parametrize("NUM_STAGES", [2, 3])
@pytest.mark.parametrize("disable_wgmma", [False, True])
def test_fp4_flat_scaled_fallback(BLOCK_K, NUM_STAGES, disable_wgmma, device, monkeypatch):
    if is_ppu():
        if torch.cuda.get_device_capability() != (9, 0):
            pytest.skip("Requires PPU1.7")
    elif is_cuda():
        pytest.skip("PPU scaled MMA regression test")
    else:
        pytest.skip("Requires the PPU backend")

    monkeypatch.setenv("DISABLE_MMA_V3", "1" if disable_wgmma else "0")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    # Compile both MMA modes independently of the JIT memory cache.
    block_scale_fp4_flat.device_caches.clear()
    torch.manual_seed(42)
    M = N = 128
    K = 512
    a_fp4 = MXFP4Tensor(size=(M, K), device=device).random()
    b_fp4 = MXFP4Tensor(size=(N, K), device=device).random()
    a = a_fp4.to_packed_tensor(dim=1)
    b = b_fp4.to_packed_tensor(dim=1)
    a_scale = torch.randint(125, 130, (M, K // 32), dtype=torch.uint8, device=device)
    b_scale = torch.randint(125, 130, (N, K // 32), dtype=torch.uint8, device=device)
    output = torch.empty((M, N), dtype=torch.float32, device=device)
    kernel = block_scale_fp4_flat[(M // 64, N // 64)](a, b, output, a_scale, b_scale, N, K, BLOCK_K, NUM_STAGES,
                                                      num_warps=4, num_stages=NUM_STAGES)

    # Decode the packed values and apply each E8M0 scale to 32 K elements.
    a_ref = a_fp4.to(torch.float32) * fp8e8m0_to_float32(a_scale).repeat_interleave(32, dim=1)
    b_ref = b_fp4.to(torch.float32) * fp8e8m0_to_float32(b_scale).repeat_interleave(32, dim=1)
    torch.testing.assert_close(output, a_ref @ b_ref.T, atol=1e-4, rtol=1e-5)
    ttgir = kernel.asm["ttgir"]
    if BLOCK_K == 32:
        assert "dot_scaled" not in ttgir
        assert "fp4_to_fp" in ttgir
        assert "arith.mulf" in ttgir
        assert "bf16" in ttgir
        if disable_wgmma:
            assert "ppu.mma.sync.aligned.m16n16k16" in kernel.asm["llir"]
        else:
            assert "warp_group_dot" in ttgir
    else:
        assert "dot_scaled" in ttgir
        assert "fp4_to_fp" not in ttgir
        if disable_wgmma:
            assert "ppu.mma.sync.aligned.m16n16k64" in kernel.asm["llir"]
        else:
            assert "warp_group_dot_scaled" in ttgir


@triton.jit
def block_scale_fp8_flat(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, N: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr,
                         BLOCK_M: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
                         SCALE_MODE: tl.constexpr, SMALL_K_SCALE_WIDTH: tl.constexpr = 1):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    ks = tl.arange(0, BLOCK_K)
    SCALE_K: tl.constexpr = BLOCK_K // 32 if BLOCK_K >= 32 else SMALL_K_SCALE_WIDTH
    SCALE_STRIDE: tl.constexpr = K // 32 if K >= 32 else SMALL_K_SCALE_WIDTH
    acc = tl.zeros((BLOCK_M, 64), tl.float32)
    for k in tl.range(0, K // BLOCK_K, num_stages=3):
        a = tl.load(a_ptr + rows[:, None] * K + k * BLOCK_K + ks[None, :])
        b = tl.load(b_ptr + cols[None, :] * K + k * BLOCK_K + ks[:, None])
        a_scale = None
        b_scale = None
        if SCALE_MODE == "lhs" or SCALE_MODE == "both":
            sk = tl.arange(0, SCALE_K)
            a_scale = tl.load(as_ptr + rows[:, None] * SCALE_STRIDE + k * (BLOCK_K // 32) + sk[None, :])
        if SCALE_MODE == "rhs" or SCALE_MODE == "both":
            sk = tl.arange(0, SCALE_K)
            b_scale = tl.load(bs_ptr + cols[:, None] * SCALE_STRIDE + k * (BLOCK_K // 32) + sk[None, :])
        acc = tl.dot_scaled(a, a_scale, A_FORMAT, b, b_scale, B_FORMAT, acc)
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc)


@pytest.mark.parametrize("a_format, b_format", [("e4m3", "e4m3"), ("e5m2", "e5m2")])
@pytest.mark.parametrize("BLOCK_K, K, scale_mode", [(16, 16, "none"), (16, 128, "none"), (32, 128, "lhs"),
                                                    (32, 128, "rhs"), (32, 128, "both"), (64, 128, "both")])
@pytest.mark.parametrize("BLOCK_M", [32, 64])
@pytest.mark.parametrize("data_pattern", ["random", "groups"])
@pytest.mark.parametrize("disable_wgmma", [False, True])
def test_fp8_scaled_fallback(a_format, b_format, BLOCK_K, K, scale_mode, BLOCK_M, data_pattern, disable_wgmma, device,
                             monkeypatch):
    if is_ppu():
        if torch.cuda.get_device_capability() != (9, 0):
            pytest.skip("Requires PPU1.7")
    elif is_cuda():
        pytest.skip("PPU scaled MMA regression test")
    else:
        pytest.skip("Requires the PPU backend")

    monkeypatch.setenv("DISABLE_MMA_V3", "1" if disable_wgmma else "0")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    # Environment flags are not part of the JIT memory-cache key.
    # Clear the cache to compile both MMA paths.
    block_scale_fp8_flat.device_caches.clear()
    torch.manual_seed(42)
    M = N = 128
    dtypes = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
    a = torch.randn((M, K), device=device)
    b = torch.randn((N, K), device=device)
    if data_pattern == "groups":
        # Vary rows and K groups to cover signs, zeros, and scale ordering.
        ks = torch.arange(K, device=device)[None, :]
        a = ((torch.arange(M, device=device)[:, None] + ks) % 17 - 8).float() / 4
        b = ((2 * torch.arange(N, device=device)[:, None] + 3 * ks) % 17 - 8).float() / 4
    a = a.to(dtypes[a_format])
    b = b.to(dtypes[b_format])
    a_scale = torch.randint(125, 130, (M, max(1, K // 32)), dtype=torch.uint8, device=device)
    b_scale = torch.randint(125, 130, (N, max(1, K // 32)), dtype=torch.uint8, device=device)
    output = torch.empty((M, N), dtype=torch.float32, device=device)
    kernel = block_scale_fp8_flat[(M // BLOCK_M, N // 64)](a, b, output, a_scale, b_scale, N, K, BLOCK_K, BLOCK_M,
                                                           a_format, b_format, scale_mode, num_warps=4, num_stages=3)

    a_ref = a.float()
    b_ref = b.float()
    if scale_mode in ("lhs", "both"):
        a_ref *= fp8e8m0_to_float32(a_scale).repeat_interleave(32, dim=1)
    if scale_mode in ("rhs", "both"):
        b_ref *= fp8e8m0_to_float32(b_scale).repeat_interleave(32, dim=1)
    torch.testing.assert_close(output, a_ref @ b_ref.T, atol=1e-4, rtol=1e-5)
    ttgir = kernel.asm["ttgir"]
    if BLOCK_K < 32 or scale_mode != "both":
        assert "dot_scaled" not in ttgir
        assert "bf16" in ttgir
        if scale_mode != "none":
            assert "arith.mulf" in ttgir
        # With RHS-only scales, the pass transposes the dot, so BM32 becomes
        # N32 and WGMMA remains eligible.
        if disable_wgmma or (BLOCK_M == 32 and scale_mode != "rhs"):
            assert "ppu.mma.sync.aligned.m16n16k16" in kernel.asm["llir"]
        else:
            assert "warp_group_dot" in ttgir
    else:
        assert "dot_scaled" in ttgir
        if disable_wgmma or BLOCK_M == 32:
            assert "ppu.mma.sync.aligned.m16n16k32" in kernel.asm["llir"]
        else:
            assert "warp_group_dot_scaled" in ttgir


@pytest.mark.parametrize("fp8_format", ["e4m3", "e5m2"])
@pytest.mark.parametrize("scale_mode", ["lhs", "rhs", "both"])
@pytest.mark.parametrize("scale_k", [1, 2])
def test_fp8_small_k_scale_shape(fp8_format, scale_mode, scale_k, device):
    if is_ppu():
        if torch.cuda.get_device_capability() != (9, 0):
            pytest.skip("Requires PPU1.7")
    elif is_cuda():
        pytest.skip("PPU scaled MMA regression test")
    else:
        pytest.skip("Requires the PPU backend")

    from triton.compiler.errors import CompilationError
    dtype = torch.float8_e4m3fn if fp8_format == "e4m3" else torch.float8_e5m2
    torch.manual_seed(42)
    a = torch.randn((64, 16), device=device).to(dtype)
    b = torch.randn((64, 16), device=device).to(dtype)
    scale = torch.randint(125, 130, (64, scale_k), dtype=torch.uint8, device=device)
    output = torch.empty((64, 64), dtype=torch.float32, device=device)
    if scale_k == 2:
        with pytest.raises(CompilationError, match="scale factor must be 16 or 32"):
            block_scale_fp8_flat[(1, 1)](a, b, output, scale, scale, 64, 16, 16, 64, fp8_format, fp8_format, scale_mode,
                                         SMALL_K_SCALE_WIDTH=scale_k, num_warps=4)
        return
    block_scale_fp8_flat[(1, 1)](a, b, output, scale, scale, 64, 16, 16, 64, fp8_format, fp8_format, scale_mode,
                                 num_warps=4)
    a_ref = a.float()
    b_ref = b.float()
    scale_ref = fp8e8m0_to_float32(scale).repeat_interleave(16, dim=1)
    if scale_mode in ("lhs", "both"):
        a_ref *= scale_ref
    if scale_mode in ("rhs", "both"):
        b_ref *= scale_ref
    torch.testing.assert_close(output, a_ref @ b_ref.T, atol=1e-4, rtol=1e-5)


@triton.jit
def wgmma_pipeline_scaled_mixed(a_ptr, b_ptr, scaled_a_ptr, scaled_b_ptr, a_scale_ptr, b_scale_ptr, output_ptr,
                                scaled_output_ptr, K: tl.constexpr, MIXED: tl.constexpr):
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    ks = tl.arange(0, 32)
    acc = tl.zeros((64, 64), tl.float32)
    scaled_acc = tl.zeros((64, 64), tl.float32)
    for k in tl.range(0, K // 32, num_stages=3):
        scaled_a = tl.load(scaled_a_ptr + rows[:, None] * K + k * 32 + ks[None, :])
        scaled_b = tl.load(scaled_b_ptr + cols[:, None] * K + k * 32 + ks[None, :])
        a_scale = tl.load(a_scale_ptr + rows[:, None] * (K // 32) + k)
        b_scale = tl.load(b_scale_ptr + cols[:, None] * (K // 32) + k)
        scaled_acc = tl.dot_scaled(scaled_a, a_scale, "e4m3", scaled_b.T, b_scale, "e4m3", scaled_acc)
        if MIXED:
            a = tl.load(a_ptr + rows[:, None] * K + k * 32 + ks[None, :])
            b = tl.load(b_ptr + cols[:, None] * K + k * 32 + ks[None, :])
            acc = tl.dot(a, b.T, acc)
    tl.store(scaled_output_ptr + rows[:, None] * 64 + cols[None, :], scaled_acc)
    if MIXED:
        tl.store(output_ptr + rows[:, None] * 64 + cols[None, :], acc)


@pytest.mark.parametrize("mixed", [False, True])
def test_scaled_dot_wgmma_pipeline(mixed, device, monkeypatch):
    if is_ppu():
        if torch.cuda.get_device_capability() != (9, 0):
            pytest.skip("Requires PPU1.7")
    elif is_cuda():
        pytest.skip("PPU scaled MMA regression test")
    else:
        pytest.skip("Requires the PPU backend")

    monkeypatch.setenv("DISABLE_MMA_V3", "0")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    wgmma_pipeline_scaled_mixed.device_caches.clear()
    torch.manual_seed(42)
    M = N = 64
    K = 128
    a = torch.randn((M, K), dtype=torch.float16, device=device) / 4
    b = torch.randn((N, K), dtype=torch.float16, device=device) / 4
    scaled_a = (torch.randn((M, K), device=device) / 4).to(torch.float8_e4m3fn)
    scaled_b = (torch.randn((N, K), device=device) / 4).to(torch.float8_e4m3fn)
    a_scale = torch.randint(125, 128, (M, K // 32), dtype=torch.uint8, device=device)
    b_scale = torch.randint(125, 128, (N, K // 32), dtype=torch.uint8, device=device)
    output = torch.empty((M, N), dtype=torch.float32, device=device)
    scaled_output = torch.empty((M, N), dtype=torch.float32, device=device)

    kernel = wgmma_pipeline_scaled_mixed[(1, )](a, b, scaled_a, scaled_b, a_scale, b_scale, output, scaled_output, K,
                                                mixed, num_warps=4, num_stages=3)

    scaled_a_ref = scaled_a.float() * fp8e8m0_to_float32(a_scale).repeat_interleave(32, dim=1)
    scaled_b_ref = scaled_b.float() * fp8e8m0_to_float32(b_scale).repeat_interleave(32, dim=1)
    torch.testing.assert_close(scaled_output, scaled_a_ref @ scaled_b_ref.T, atol=1e-3, rtol=1e-3)
    if mixed:
        torch.testing.assert_close(output, a.float() @ b.float().T, atol=1e-3, rtol=1e-3)

    ttgir = kernel.asm["ttgir"]
    ir_lines = ttgir.splitlines()
    assert kernel.asm["llir"].count("wgmma.wait_group.sync.aligned") == 2
    assert any("ttpg.warp_group_dot_scaled" in line and "isAsync = true" in line for line in ir_lines)
    assert any("ttpg.warp_group_dot_wait" in line and "pendings = 0" in line for line in ir_lines)
    if mixed:
        assert any("ttpg.warp_group_dot " in line and "isAsync = true" in line for line in ir_lines)
