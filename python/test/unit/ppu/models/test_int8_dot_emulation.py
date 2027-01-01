import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_ppu


@triton.jit
def matmul_kernel_int8_initc(a_ptr, b_ptr, c_ptr, c_init_ptr, M, N, K, BLOCK_SIZE_M: tl.constexpr,
                             BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_cm = offs_am[:, None] * N + offs_bn[None, :]
    acc = tl.load(c_init_ptr + offs_cm)
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        a = tl.load(a_ptr + offs_am[:, None] * K + offs_k[None, :])
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_bn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + offs_cm, acc)


# Exact int32 accumulation across K tiles (int64 reference). Overflow cases
# are cap90-only: pre-cap90 native int8 MMA saturates instead of wrapping.
requires_cap90 = pytest.mark.skipif(not (is_ppu() and torch.cuda.get_device_capability()[0] >= 9),
                                    reason="requires cap90 int8 dot emulation")


@pytest.mark.parametrize("K, BLOCK_K, fill, init", [
    (4096, 128, "min", "one"),
    pytest.param(4096, 128, "random", "random", marks=requires_cap90),
    pytest.param(128, 128, "min", "int32max", marks=requires_cap90),
])
def test_int8_dot_exact_accumulation(K, BLOCK_K, fill, init):
    device = "cuda"
    torch.manual_seed(0)
    M, N = 16, 64
    if fill == "min":
        A = torch.full((M, K), -128, dtype=torch.int8, device=device)
        B = torch.full((K, N), -128, dtype=torch.int8, device=device)
    else:
        A = torch.randint(-128, 127, (M, K), dtype=torch.int8, device=device)
        B = torch.randint(-128, 127, (K, N), dtype=torch.int8, device=device)
    if init == "one":
        C_init = torch.ones((M, N), dtype=torch.int32, device=device)
    elif init == "int32max":
        C_init = torch.full((M, N), 2**31 - 1, dtype=torch.int32, device=device)
    else:
        C_init = torch.randint(-2**31, 2**31 - 1, (M, N), dtype=torch.int32, device=device)
    C_ref = (A.cpu().to(torch.int64) @ B.cpu().to(torch.int64) + C_init.cpu().to(torch.int64)).to(torch.int32)
    C_tri = torch.empty((M, N), dtype=torch.int32, device=device)
    matmul_kernel_int8_initc[(M // 16, N // 64)](A, B, C_tri, C_init, M, N, K, BLOCK_SIZE_M=16, BLOCK_SIZE_N=64,
                                                 BLOCK_SIZE_K=BLOCK_K, num_warps=4)
    assert torch.equal(C_ref, C_tri.cpu())


# M=64 per CTA so the emulated fp16 dot takes the WGMMA path, not per-warp MMA.
@pytest.mark.parametrize("init", ["one", "int32max"])
@requires_cap90
def test_int8_dot_wgmma_exact_accumulation(init):
    device = "cuda"
    torch.manual_seed(0)
    M, N, K, BLOCK_K = 64, 64, 4096, 128
    A = torch.full((M, K), -128, dtype=torch.int8, device=device)
    B = torch.full((K, N), -128, dtype=torch.int8, device=device)
    if init == "one":
        C_init = torch.ones((M, N), dtype=torch.int32, device=device)
    else:
        C_init = torch.full((M, N), 2**31 - 1, dtype=torch.int32, device=device)
    C_ref = (A.cpu().to(torch.int64) @ B.cpu().to(torch.int64) + C_init.cpu().to(torch.int64)).to(torch.int32)
    C_tri = torch.empty((M, N), dtype=torch.int32, device=device)
    k = matmul_kernel_int8_initc[(M // 64, N // 64)](A, B, C_tri, C_init, M, N, K, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64,
                                                     BLOCK_SIZE_K=BLOCK_K, num_warps=4)
    assert "warp_group_dot" in k.asm["ttgir"]
    assert torch.equal(C_ref, C_tri.cpu())
