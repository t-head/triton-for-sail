import pytest
import torch
import triton
import triton.language as tl

torch.set_printoptions(profile="full")


@triton.jit
def load_kernel_aiu(a_ptr, c_ptr, M, K, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    pid_m = pid % num_pid_m
    pid_k = pid // num_pid_m

    offs_am = pid_m * BLOCK_SIZE_M
    offs_ak = pid_k * BLOCK_SIZE_K

    a_block_ptr = tl.make_block_ptr(a_ptr, (M, K), (K, 1), (offs_am, offs_ak), (BLOCK_SIZE_M, BLOCK_SIZE_K), (1, 0))
    a = tl.aiu_load(a_block_ptr)

    c = a.to(tl.float16)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_ck = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    c_ptr = c_ptr + K * offs_cm[:, None] + offs_ck[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_ck[None, :] < K)
    tl.store(c_ptr, c, mask=c_mask)


@pytest.mark.parametrize("num_stages", [2, 4])
@pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
@pytest.mark.parametrize("M, K", [(1024, 1024)])
@pytest.mark.parametrize(
    "BLOCK_M, BLOCK_K",
    [(32, 32), (32, 64), (64, 64), (64, 128), (64, 256), (128, 64), (128, 128), (128, 256), (256, 256)],
)
def test_aiu_load(num_stages, M, K, BLOCK_M, BLOCK_K, num_warps):
    device = "cuda"
    torch.manual_seed(42)
    A = torch.randn((M, K), dtype=torch.float16, device=device)
    C = torch.empty((M, K), dtype=torch.float16, device=device)

    load_kernel_aiu[(triton.cdiv(M, BLOCK_M) * triton.cdiv(K, BLOCK_K), 1, 1)](A, C, M, K, BLOCK_M, BLOCK_K,
                                                                               num_warps=num_warps,
                                                                               num_stages=num_stages)

    torch.testing.assert_close(A, C, rtol=1e-3, atol=1e-3)


# test_aiu_load(1, 32, 32)
# test_aiu_load(2, 32, 32)
# test_aiu_load(2, 32, 64, 2)
# test_aiu_load(2, 32, 32, 32, 32, 1)
# test_aiu_load(2, 32, 32, 32, 32, 8)
# test_aiu_load(4, 32, 32, 32, 32, 8)


@triton.jit
def matmul_kernel_aiu(
    a_ptr,
    b_ptr,
    c_ptr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    offs_am = pid_m * BLOCK_SIZE_M
    offs_bn = pid_n * BLOCK_SIZE_N
    offs_k = 0
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    a_tensor_ptr = tl.make_block_ptr(a_ptr, (M, K), (stride_am, stride_ak), (offs_am, offs_k),
                                     (BLOCK_SIZE_M, BLOCK_SIZE_K), (1, 0))
    b_tensor_ptr = tl.make_block_ptr(b_ptr, (K, N), (stride_bk, stride_bn), (offs_k, offs_bn),
                                     (BLOCK_SIZE_K, BLOCK_SIZE_N), (1, 0))

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.aiu_load(a_tensor_ptr)
        b = tl.aiu_load(b_tensor_ptr)
        accumulator = tl.dot(a, b, acc=accumulator)
        a_tensor_ptr = tl.advance(a_tensor_ptr, (0, BLOCK_SIZE_K))
        b_tensor_ptr = tl.advance(b_tensor_ptr, (BLOCK_SIZE_K, 0))

    c = accumulator.to(tl.float16)

    # -----------------------------------------------------------
    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m * BLOCK_SIZE_M
    offs_cn = pid_n * BLOCK_SIZE_N
    c_tensor_ptr = tl.make_block_ptr(c_ptr, (M, N), (stride_cm, stride_cn), (offs_cm, offs_cn),
                                     (BLOCK_SIZE_M, BLOCK_SIZE_N), (1, 0))
    tl.store(c_tensor_ptr, c)


@triton.jit
def matmul_kernel_aiu_mixed_load(
    a_ptr,
    b_ptr,
    c_ptr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_ak = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak)

    offs_bn = pid_n * BLOCK_SIZE_N
    offs_k = 0
    b_tensor_ptr = tl.make_block_ptr(b_ptr, (K, N), (stride_bk, stride_bn), (offs_k, offs_bn),
                                     (BLOCK_SIZE_K, BLOCK_SIZE_N), (1, 0))

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_ak[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.aiu_load(b_tensor_ptr)
        accumulator = tl.dot(a, b, acc=accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_tensor_ptr = tl.advance(b_tensor_ptr, (BLOCK_SIZE_K, 0))

    c = accumulator.to(tl.float16)

    # -----------------------------------------------------------
    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


@pytest.mark.parametrize("num_stages", [2, 4])
@pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
@pytest.mark.parametrize("M, N, K", [(1024, 1024, 1024)])
@pytest.mark.parametrize(
    "BLOCK_M, BLOCK_N, BLOCK_K",
    [
        (32, 32, 32),
        (64, 64, 64),
        (128, 64, 64),
        (128, 128, 64),
        (128, 256, 64),
        (64, 64, 128),
        (128, 128, 128),
        (64, 64, 256),
    ],
)
@pytest.mark.parametrize("mixed_load", [False, True])
def test_aiu_matmul(num_stages, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, mixed_load):
    device = "cuda"

    torch.manual_seed(42)
    A = torch.randn((M, K), dtype=torch.float16, device=device)
    B = torch.randn((K, N), dtype=torch.float16, device=device)
    C = torch.empty((M, N), dtype=torch.float16, device=device)

    if mixed_load is True:
        matmul_kernel_aiu_mixed_load[(triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1, 1)](
            A,
            B,
            C,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            M,
            N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        matmul_kernel_aiu[(triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1, 1)](
            A,
            B,
            C,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            M,
            N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    ref_out = torch.matmul(A.to(torch.float32), B.to(torch.float32)).to(torch.float16)

    torch.testing.assert_close(ref_out, C, rtol=1e-3, atol=1e-3)


# test_aiu_matmul(2, 32, 32, 32, 32, 32, 32, 4, False)
# test_aiu_matmul(2, 64, 64, 64, 32, 32, 32, 4, False)


def _strided_aiu_input(rows, V, S, dtype):
    padded_rows = triton.cdiv(rows, 64) * 64
    # Keep both real-stride and old dense-stride accesses inside the allocation.
    size = (padded_rows - 1) * max(S, V) + 128
    generator = torch.Generator(device="cpu").manual_seed(42)
    a = torch.randint(-8, 9, (size,), dtype=torch.int16, device="cpu", generator=generator).to(dtype)
    ref = torch.zeros((padded_rows, 128), dtype=dtype, device="cpu")
    ref[:rows, :V] = a.as_strided((rows, V), (S, 1))
    return a, ref


@triton.jit
def _load_strided_aiu(a_ptr, c_ptr, ROWS: tl.constexpr, V, S, ORDER: tl.constexpr):
    row = tl.program_id(0) * 64
    if ORDER == (1, 0):
        block_ptr = tl.make_block_ptr(a_ptr, (ROWS, V), (S, 1), (row, 0), (64, 128), ORDER)
        values = tl.aiu_load(block_ptr)
    else:
        block_ptr = tl.make_block_ptr(a_ptr, (V, ROWS), (1, S), (0, row), (128, 64), ORDER)
        values = tl.trans(tl.aiu_load(block_ptr))
    offsets = (row + tl.arange(0, 64))[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(c_ptr + offsets, values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("static", [False, True], ids=["runtime", "constexpr"])
@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
@pytest.mark.parametrize("V, S", [(128, 128), (128, 192), (100, 128), (128, 64), (128, 65600)])
def test_aiu_load_strided(dtype, static, order, V, S):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Strided AIU block pointers require capability 8.9")
    rows = 200
    a_cpu, ref = _strided_aiu_input(rows, V, S, dtype)
    a = a_cpu.to("cuda")
    c = torch.empty_like(ref, device="cuda")
    v_arg, s_arg = (tl.constexpr(V), tl.constexpr(S)) if static else (V, S)
    kernel = _load_strided_aiu[(triton.cdiv(rows, 64),)](
        a, c, rows, v_arg, s_arg, order, num_warps=4, num_stages=1)
    assert (kernel.src.signature["V"] == "constexpr") == static
    assert (kernel.src.signature["S"] == "constexpr") == static
    assert kernel.asm["ttir"].count("tt.aiu_load") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    torch.testing.assert_close(c.cpu().view(torch.int16), ref.view(torch.int16), rtol=0, atol=0)


@triton.jit
def _sum_strided_aiu(a_ptr, c_ptr, ROWS, V, S, ORDER: tl.constexpr):
    if ORDER == (1, 0):
        block_ptr = tl.make_block_ptr(a_ptr, (ROWS, V), (S, 1), (0, 0), (64, 128), ORDER)
    else:
        block_ptr = tl.make_block_ptr(a_ptr, (V, ROWS), (1, S), (0, 0), (128, 64), ORDER)
    acc = tl.zeros((64, 128), dtype=tl.float32)
    for _ in range(tl.cdiv(ROWS, 64)):
        values = tl.aiu_load(block_ptr)
        if ORDER == (0, 1):
            values = tl.trans(values)
        acc += values.to(tl.float32)
        if ORDER == (1, 0):
            block_ptr = tl.advance(block_ptr, (64, 0))
        else:
            block_ptr = tl.advance(block_ptr, (0, 64))
    offsets = tl.arange(0, 64)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(c_ptr + offsets, acc)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
@pytest.mark.parametrize("num_stages", [1, 3])
def test_aiu_load_strided_advance(dtype, order, num_stages):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Strided AIU block pointers require capability 8.9")
    rows, V, S = 200, 100, 192
    a_cpu, tiles = _strided_aiu_input(rows, V, S, dtype)
    ref = tiles.float().reshape(-1, 64, 128).sum(dim=0).to(dtype)
    a = a_cpu.to("cuda")
    c = torch.empty_like(ref, device="cuda")
    kernel = _sum_strided_aiu[(1,)](a, c, rows, V, S, order, num_warps=4, num_stages=num_stages)
    assert kernel.asm["ttir"].count("tt.aiu_load") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    torch.testing.assert_close(c.cpu().view(torch.int16), ref.view(torch.int16), rtol=0, atol=0)


@triton.jit
def _matmul_strided_aiu(a_ptr, b_ptr, c_ptr, S, ORDER: tl.constexpr):
    if ORDER == (1, 0):
        ap = tl.make_block_ptr(a_ptr, (32, 128), (S, 1), (0, 0), (32, 32), ORDER)
    else:
        ap = tl.make_block_ptr(a_ptr, (128, 32), (1, S), (0, 0), (32, 32), ORDER)
    bp = tl.make_block_ptr(b_ptr, (128, 32), (32, 1), (0, 0), (32, 32), (1, 0))
    acc = tl.zeros((32, 32), tl.float32)
    for _ in range(4):
        a = tl.aiu_load(ap)
        if ORDER == (0, 1):
            a = tl.trans(a)
        b = tl.aiu_load(bp)
        acc = tl.dot(a, b, acc)
        if ORDER == (1, 0):
            ap = tl.advance(ap, (0, 32))
        else:
            ap = tl.advance(ap, (32, 0))
        bp = tl.advance(bp, (32, 0))
    offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(c_ptr + offsets, acc)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
@pytest.mark.parametrize("num_stages", [1, 3])
def test_aiu_strided_matmul_pipeline(dtype, order, num_stages):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Strided AIU block pointers require capability 8.9")
    generator = torch.Generator(device="cpu").manual_seed(42)
    a_cpu = torch.randint(-3, 4, (32, 160), generator=generator).to(dtype)
    b_cpu = torch.randint(-3, 4, (128, 32), generator=generator).to(dtype)
    ref = a_cpu[:, :128].float() @ b_cpu.float()
    a, b = a_cpu.to("cuda"), b_cpu.to("cuda")
    c = torch.empty((32, 32), dtype=torch.float32, device="cuda")
    kernel = _matmul_strided_aiu[(1,)](a, b, c, 160, order, num_warps=4, num_stages=num_stages)
    torch.testing.assert_close(c.cpu().view(torch.int32), ref.view(torch.int32), rtol=0, atol=0)
    assert kernel.asm["ttir"].count("tt.aiu_load") == 2
    assert "cp.async.aiu" in kernel.asm["llir"]
    if num_stages > 1:
        control = _matmul_strided_aiu.warmup(a, b, c, 160, order, num_warps=4, num_stages=1, grid=(1,))
        assert (kernel.asm["ttgir"].count("async_aiu_copy_global_to_local") >
                control.asm["ttgir"].count("async_aiu_copy_global_to_local"))


@triton.jit(do_not_specialize=["S", "I"])
def _aiu_stride_contract(a_ptr, c_ptr, S, I, STATIC: tl.constexpr, SC: tl.constexpr, IC: tl.constexpr):
    if STATIC:
        s: tl.constexpr = SC
        inner: tl.constexpr = IC
    else:
        s = S
        inner = I
    # One valid row keeps compile-only input buffers small even for large strides.
    p = tl.make_block_ptr(a_ptr, (1, 32), (s, inner), (0, 0), (32, 32), (1, 0))
    a = tl.aiu_load(p)
    tl.store(c_ptr + tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :], a)


@pytest.mark.parametrize("static", [False, True], ids=["runtime", "constexpr"])
@pytest.mark.parametrize("stride, inner", [(48, 2), (0, 1), (-1, 1), (1 << 39, 1)])
def test_aiu_stride_compile_time_contract(static, stride, inner, capfd):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires capability 8.9")
    a = torch.empty((64,), dtype=torch.float16, device="cuda")
    c = torch.empty((32, 32), dtype=torch.float16, device="cuda")
    if static:
        with pytest.raises((triton.CompilationError, RuntimeError)):
            _aiu_stride_contract.warmup(a, c, stride, inner, static, stride, inner, debug=False,
                                       num_warps=4, num_stages=1, grid=(1,))
        assert "AIU loads require" in capfd.readouterr().err
        return
    # Compile-only: callers must guarantee valid strides; never launch these inputs.
    kernel = _aiu_stride_contract.warmup(a, c, stride, inner, static, stride, inner, debug=False,
                                       num_warps=4, num_stages=1, grid=(1,))
    assert kernel.src.signature["S"] != "constexpr"
    assert kernel.src.signature["I"] != "constexpr"
    assert kernel.asm["ttir"].count("tt.aiu_load") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    assert "__assertfail" not in kernel.asm["llir"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_aiu_row_stride_64bit_codegen(dtype):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires capability 8.9")
    stride = (1 << 31) + 16
    a = torch.empty((1,), dtype=dtype, device="cuda")
    c = torch.empty_like(a)
    kernel = _load_strided_aiu.warmup(a, c, 2, tl.constexpr(32), tl.constexpr(stride), (1, 0),
                                    num_warps=4, num_stages=1, grid=(1,))
    copies = [line for line in kernel.asm["llir"].splitlines() if "cp.async.aiu" in line]
    assert copies and all(f"i64 {stride * 2}" in line for line in copies)


@triton.jit(do_not_specialize=["S", "I"])
def _aiu_stride_proof(a_ptr, c_ptr, S, I, PROOF: tl.constexpr, IC: tl.constexpr = 1):
    if PROOF == "constant":
        s = 64
        inner = IC
    elif PROOF == "folded":
        s = S * 0 + 64
        inner = I * 0 + IC
    elif PROOF == "partial":
        s = 64
        inner = I
    else:
        s = S
        inner = I
    p = tl.make_block_ptr(a_ptr, (32, 32), (s, inner), (0, 0), (32, 32), (1, 0))
    values = tl.aiu_load(p)
    offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(c_ptr + offsets, values)


@pytest.mark.parametrize("proof", ["constant", "folded", "partial", "dynamic"])
def test_aiu_stride_proof(proof):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires capability 8.9")
    a_cpu = (torch.arange(32 * 64) % 17 - 8).to(torch.float16).reshape(32, 64)
    a = a_cpu.to("cuda")
    c = torch.empty((32, 32), dtype=torch.float16, device="cuda")
    kernel = _aiu_stride_proof[(1,)](a, c, 64, 1, proof, debug=False, num_warps=4, num_stages=1)
    assert kernel.src.signature["S"] != "constexpr"
    assert kernel.src.signature["I"] != "constexpr"
    assert kernel.asm["ttir"].count("tt.aiu_load") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    assert "__assertfail" not in kernel.asm["llir"]
    torch.testing.assert_close(c.cpu().view(torch.int16), a_cpu[:, :32].view(torch.int16), rtol=0, atol=0)


@pytest.mark.parametrize("proof", ["constant", "folded"])
def test_aiu_stride_proof_invalid_compile(proof, capfd):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires capability 8.9")
    a = torch.empty((32, 64), dtype=torch.float16, device="cuda")
    c = torch.empty((32, 32), dtype=torch.float16, device="cuda")
    with pytest.raises((triton.CompilationError, RuntimeError)):
        _aiu_stride_proof.warmup(a, c, 64, 1, proof, IC=2, debug=False,
                                num_warps=4, num_stages=1, grid=(1,))
    assert "AIU loads require" in capfd.readouterr().err


@pytest.mark.parametrize("proof, stride, inner", [("partial", 64, 2), ("dynamic", 0, 1)])
def test_aiu_stride_unknown_unchecked(proof, stride, inner):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires capability 8.9")
    # Compile-only: callers must guarantee valid strides; never launch these inputs.
    a = torch.empty((32, 64), dtype=torch.float16, device="cuda")
    c = torch.empty((32, 32), dtype=torch.float16, device="cuda")
    kernel = _aiu_stride_proof.warmup(a, c, stride, inner, proof, debug=False,
                                    num_warps=4, num_stages=1, grid=(1,))
    assert kernel.src.signature["S"] != "constexpr"
    assert kernel.src.signature["I"] != "constexpr"
    assert kernel.asm["ttir"].count("tt.aiu_load") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    assert "__assertfail" not in kernel.asm["llir"]


def test_aiu_dense_stride_same_ssa():
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("Requires capability 8.0")
    a_cpu = (torch.arange(32 * 32) % 17 - 8).to(torch.float16).reshape(32, 32)
    a = a_cpu.to("cuda")
    c = torch.empty_like(a)
    # load_kernel_aiu uses the same runtime K for row width and row stride.
    kernel = load_kernel_aiu.warmup(a, c, 32, 32, 32, 32, debug=False,
                                    num_warps=4, num_stages=1, grid=(1,))
    assert kernel.src.signature["K"] != "constexpr"
    assert kernel.asm["ttir"].count("tt.aiu_load") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    assert "__assertfail" not in kernel.asm["llir"]
    load_kernel_aiu[(1,)](a, c, 32, 32, 32, 32, debug=False, num_warps=4, num_stages=1)
    torch.testing.assert_close(c.cpu().view(torch.int16), a_cpu.view(torch.int16), rtol=0, atol=0)
