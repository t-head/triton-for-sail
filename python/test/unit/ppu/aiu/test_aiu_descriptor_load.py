"""
Test AIU descriptor load patterns.
Covers descending and transposed descriptor load regressions:
1. Descending-order descriptor loads (e.g. reverse K-loop in mamba3 dqkv):
   The pipeliner's last pre-fetch produces a negative zOffset/start_c,
   which violates the PPU AIU hardware constraint (zOffset/start_c must be >= 0).
   Fix: peel the pipelined epilogue while retaining AIU loads.
2. Multi-use descriptor loads (direct + tl.trans, e.g. mamba3 ssm_states):
   A descriptor load result used both directly as dot operand B and via
   tl.trans as another dot operand B.
   Fix: normal AIU load + downstream memdesc_trans for the transposed view.
"""
import pytest
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


def _alloc_fn(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


triton.set_allocator(_alloc_fn)


# ============================================================================
# Test 1: Descending-order descriptor load (reverse K-loop matmul)
# ============================================================================
@triton.jit
def _matmul_descend(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid % tl.cdiv(M, BLOCK_M)
    pid_n = pid // tl.cdiv(M, BLOCK_M)
    num_k = tl.cdiv(K, BLOCK_K)
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1], block_shape=[BLOCK_K, BLOCK_N])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_idx in range(0, num_k):
        # Descending: iterate K from high to low
        offs_k = (num_k - 1 - k_idx) * BLOCK_K
        a = a_desc.load([pid_m * BLOCK_M, offs_k])
        b = b_desc.load([offs_k, pid_n * BLOCK_N])
        acc = tl.dot(a, b, acc=acc)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@pytest.mark.parametrize("num_stages", [1, 2, 3])
@pytest.mark.parametrize("num_warps", [1, 2])
@pytest.mark.parametrize("M, K, N", [(512, 512, 512), (1024, 256, 512)])
def test_descriptor_descend(num_stages, num_warps, M, K, N):
    """Descending K-loop retains AIU loads without negative tail prefetches."""
    BM, BK, BN = 64, 64, 64
    torch.manual_seed(42)
    A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    B = torch.randn((K, N), dtype=torch.bfloat16, device="cuda")
    C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), )
    kernel = _matmul_descend[grid](
        A,
        B,
        C,
        M,
        N,
        K,
        BLOCK_M=BM,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_stages=num_stages,
        num_warps=num_warps,
    )
    ttir = kernel.asm["ttir"]
    assert ttir.count("tt.aiu_load") == 2
    assert "tt.load " not in ttir
    assert "cp.async.aiu" in kernel.asm["llir"]
    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, atol=1.0, rtol=1e-2)


# ============================================================================
# Test 2: Descriptor load used both directly and via tl.trans (mamba ssm)
# ============================================================================
@triton.jit
def _ssm_multi_use(
    DO_ptr,
    Q_ptr,
    SSM_ptr,
    Out1_ptr,
    Out2_ptr,
    seqlen,
    headdim_v,
    K_ssm,
    CHUNK: tl.constexpr,
    HQK: tl.constexpr,
    HV: tl.constexpr,
):
    num_chunks = tl.cdiv(seqlen, CHUNK)
    do_desc = tl.make_tensor_descriptor(DO_ptr, shape=[seqlen, headdim_v], strides=[headdim_v, 1],
                                        block_shape=[CHUNK, HV])
    q_desc = tl.make_tensor_descriptor(Q_ptr, shape=[seqlen, HQK], strides=[HQK, 1], block_shape=[CHUNK, HQK])
    ssm_desc = tl.make_tensor_descriptor(SSM_ptr, shape=[headdim_v, K_ssm], strides=[K_ssm, 1], block_shape=[HV, HQK])
    acc1 = tl.zeros((CHUNK, HQK), dtype=tl.float32)
    acc2 = tl.zeros((CHUNK, HV), dtype=tl.float32)
    for c in range(num_chunks):
        do_blk = do_desc.load([c * CHUNK, 0])
        q_blk = q_desc.load([c * CHUNK, 0])
        ssm_blk = ssm_desc.load([0, c * HQK])
        # Multi-use: ssm directly as operand B + transposed as operand B
        acc1 += tl.dot(do_blk, ssm_blk)
        acc2 += tl.dot(q_blk, tl.trans(ssm_blk))
    offs_s = tl.arange(0, CHUNK)
    tl.store(Out1_ptr + offs_s[:, None] * HQK + tl.arange(0, HQK)[None, :], acc1.to(tl.bfloat16))
    tl.store(Out2_ptr + offs_s[:, None] * HV + tl.arange(0, HV)[None, :], acc2.to(tl.bfloat16))


@pytest.mark.parametrize("num_stages", [1, 2, 3])
@pytest.mark.parametrize("num_warps", [1, 2])
@pytest.mark.parametrize("seqlen, headdim_qk, headdim_v", [(1024, 64, 16), (512, 64, 16), (256, 64, 16)])
def test_descriptor_multi_use_trans(num_stages, num_warps, seqlen, headdim_qk, headdim_v):
    """Descriptor load used both directly and via tl.trans — the mamba ssm pattern."""
    CHUNK = 64
    num_chunks = seqlen // CHUNK
    K_SSM = num_chunks * headdim_qk
    torch.manual_seed(42)
    DO = torch.randn((seqlen, headdim_v), dtype=torch.bfloat16, device="cuda")
    Q = torch.randn((seqlen, headdim_qk), dtype=torch.bfloat16, device="cuda")
    SSM = torch.randn((headdim_v, K_SSM), dtype=torch.bfloat16, device="cuda")
    O1 = torch.empty((CHUNK, headdim_qk), dtype=torch.bfloat16, device="cuda")
    O2 = torch.empty((CHUNK, headdim_v), dtype=torch.bfloat16, device="cuda")
    kernel = _ssm_multi_use[(1, )](DO, Q, SSM, O1, O2, seqlen, headdim_v, K_SSM, CHUNK=CHUNK, HQK=headdim_qk,
                                   HV=headdim_v, num_stages=num_stages, num_warps=num_warps)
    ttir = kernel.asm["ttir"]
    assert ttir.count("tt.aiu_load") == 3
    assert "tt.load " not in ttir
    assert ttir.count("tt.trans ") == 1
    assert "cp.async.aiu" in kernel.asm["llir"]
    ref1 = torch.zeros((CHUNK, headdim_qk), dtype=torch.float32, device="cuda")
    ref2 = torch.zeros((CHUNK, headdim_v), dtype=torch.float32, device="cuda")
    for c in range(num_chunks):
        d = DO[c * CHUNK:(c + 1) * CHUNK].float()
        q = Q[c * CHUNK:(c + 1) * CHUNK].float()
        s = SSM[:, c * headdim_qk:(c + 1) * headdim_qk].float()
        ref1 += d @ s
        ref2 += q @ s.T
    torch.testing.assert_close(O1.float(), ref1, atol=2.0, rtol=1e-2)
    torch.testing.assert_close(O2.float(), ref2, atol=2.0, rtol=1e-2)


# ============================================================================
# Test 3: Single-use descriptor load + tl.trans (fused path)
# ============================================================================
@triton.jit
def _desc_trans_dot(
    A_ptr,
    B_ptr,
    C_ptr,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(A_ptr, shape=[BLOCK_M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(B_ptr, shape=[BLOCK_N, K], strides=[K, 1], block_shape=[BLOCK_N, BLOCK_K])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = a_desc.load([0, k * BLOCK_K])
        b = b_desc.load([0, k * BLOCK_K])
        acc += tl.dot(a, tl.trans(b))  # single trans use → fused AIU load
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    tl.store(C_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :], acc.to(tl.bfloat16))


@pytest.mark.parametrize("num_stages", [1, 2, 3])
@pytest.mark.parametrize("num_warps", [1, 2])
@pytest.mark.parametrize("M, K, N", [(64, 256, 64), (64, 512, 64)])
def test_descriptor_trans_dot(num_stages, num_warps, M, K, N):
    """Single-use descriptor load fused with tl.trans into transposed AIU load."""
    torch.manual_seed(42)
    A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    B = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
    C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
    kernel = _desc_trans_dot[(1, )](A, B, C, K, BLOCK_M=M, BLOCK_K=64, BLOCK_N=N, num_stages=num_stages,
                                    num_warps=num_warps)
    ttir = kernel.asm["ttir"]
    assert ttir.count("tt.aiu_load") == 2
    assert "tt.load " not in ttir
    assert "tt.trans " not in ttir
    assert "cp.async.aiu" in kernel.asm["llir"]
    ref = A.float() @ B.float().T
    torch.testing.assert_close(C.float(), ref, atol=1.0, rtol=1e-2)


@triton.jit
def _descriptor_padded_stride(
    input_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    blocks_per_row = tl.cdiv(COLS, BLOCK_COLS)
    block_row = pid // blocks_per_row
    block_col = pid % blocks_per_row
    desc = tl.make_tensor_descriptor(input_ptr, shape=[ROWS, COLS], strides=[ROW_STRIDE, 1],
                                     block_shape=[BLOCK_ROWS, BLOCK_COLS])
    values = desc.load([block_row * BLOCK_ROWS, block_col * BLOCK_COLS])
    offsets = (block_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None] * COLS
    offsets += block_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)[None, :]
    tl.store(output_ptr + offsets, values)


def test_descriptor_padded_stride():
    rows, cols, row_stride = 32, 32, 48
    block_rows, block_cols = 16, 32
    torch.manual_seed(42)
    input = torch.randn((rows, row_stride), dtype=torch.bfloat16, device="cuda")
    output = torch.empty((rows, cols), dtype=torch.bfloat16, device="cuda")
    grid = (triton.cdiv(rows, block_rows) * triton.cdiv(cols, block_cols), )
    kernel = _descriptor_padded_stride[grid](
        input,
        output,
        ROWS=rows,
        COLS=cols,
        ROW_STRIDE=row_stride,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    if torch.cuda.get_device_capability() == (8, 9):
        assert "tt.aiu_load" in kernel.asm["ttir"]
        assert "tt.load " not in kernel.asm["ttir"]
        assert "cp.async.aiu" in kernel.asm["llir"]
    else:
        assert "tt.load " in kernel.asm["ttir"]
        assert "tt.aiu_load" not in kernel.asm["ttir"]
        assert "cp.async.aiu" not in kernel.asm["llir"]
    torch.testing.assert_close(output, input[:, :cols], atol=0, rtol=0)


@triton.jit
def _descriptor_dynamic_padded_stride(
    input_ptr,
    output_ptr,
    rows,
    cols,
    row_stride,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    blocks_per_row = tl.cdiv(cols, BLOCK_COLS)
    block_row = pid // blocks_per_row
    block_col = pid % blocks_per_row
    desc = tl.make_tensor_descriptor(input_ptr, shape=[rows, cols], strides=[row_stride, 1],
                                     block_shape=[BLOCK_ROWS, BLOCK_COLS])
    values = desc.load([block_row * BLOCK_ROWS, block_col * BLOCK_COLS])
    offsets = (block_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None] * cols
    offsets += block_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)[None, :]
    tl.store(output_ptr + offsets, values)


def test_descriptor_dynamic_padded_stride():
    rows, cols, row_stride = 32, 32, 48
    block_rows, block_cols = 16, 32
    torch.manual_seed(42)
    input = torch.randn((rows, row_stride), dtype=torch.bfloat16, device="cuda")
    output = torch.empty((rows, cols), dtype=torch.bfloat16, device="cuda")
    grid = (triton.cdiv(rows, block_rows) * triton.cdiv(cols, block_cols), )
    kernel = _descriptor_dynamic_padded_stride[grid](input, output, rows, cols, row_stride, BLOCK_ROWS=block_rows,
                                                     BLOCK_COLS=block_cols)
    torch.testing.assert_close(output, input[:, :cols], atol=0, rtol=0)
    assert "tt.load " in kernel.asm["ttir"]
    assert "tt.aiu_load" not in kernel.asm["ttir"]
    assert "cp.async.aiu" not in kernel.asm["llir"]


@triton.jit
def _descriptor_nan_padding(
    input_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    OUTPUT_COLS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    block_row = tl.program_id(0)
    block_col = tl.program_id(1)
    desc = tl.make_tensor_descriptor(input_ptr, shape=[ROWS, COLS], strides=[COLS, 1],
                                     block_shape=[BLOCK_ROWS, BLOCK_COLS], padding_option="nan")
    values = desc.load([block_row * BLOCK_ROWS, block_col * BLOCK_COLS])
    rows = block_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = block_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    tl.store(output_ptr + rows[:, None] * OUTPUT_COLS + cols[None, :], values)


def test_descriptor_nan_padding_falls_back_from_aiu():
    rows, cols = 48, 48
    output_rows, output_cols = 64, 64
    block_rows, block_cols = 32, 32
    torch.manual_seed(42)
    input = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda")
    output = torch.empty((output_rows, output_cols), dtype=torch.bfloat16, device="cuda")
    kernel = _descriptor_nan_padding[(2, 2)](input, output, ROWS=rows, COLS=cols, OUTPUT_COLS=output_cols,
                                             BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols)
    expected = torch.full_like(output, float("nan"))
    expected[:rows, :cols] = input
    torch.testing.assert_close(output, expected, atol=0, rtol=0, equal_nan=True)
    assert "tt.load " in kernel.asm["ttir"]
    assert "tt.aiu_load" not in kernel.asm["ttir"]
    assert "cp.async.aiu" not in kernel.asm["llir"]


@triton.jit(do_not_specialize=["S"])
def _descriptor_strided_copy(input_ptr, output_ptr, S, ROWS: tl.constexpr, COLS: tl.constexpr, TRANSPOSE: tl.constexpr):
    row = tl.program_id(0) * 64
    desc = tl.make_tensor_descriptor(input_ptr, shape=[ROWS, COLS], strides=[S, 1], block_shape=[64, 128])
    values = desc.load([row, 0])
    rows = row + tl.arange(0, 64)
    cols = tl.arange(0, 128)
    if TRANSPOSE:
        values = tl.trans(values)
        offsets = rows[None, :] * 128 + cols[:, None]
    else:
        offsets = rows[:, None] * 128 + cols[None, :]
    tl.store(output_ptr + offsets, values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("static", [True, False], ids=["constexpr", "runtime"])
@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("V, S", [(128, 128), (128, 192), (100, 128), (128, 64), (128, 65600)])
def test_descriptor_strided_copy(dtype, static, transpose, V, S):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Strided descriptor AIU loads require capability 8.9")
    rows = 200
    padded_rows = triton.cdiv(rows, 64) * 64
    # Keep both real-stride and old dense-stride accesses inside the allocation.
    size = (padded_rows - 1) * max(S, V) + 128
    generator = torch.Generator(device="cpu").manual_seed(42)
    input_cpu = torch.randint(-8, 9, (size, ), dtype=torch.int16, device="cpu", generator=generator).to(dtype)
    ref = torch.zeros((padded_rows, 128), dtype=dtype, device="cpu")
    ref[:rows, :V] = input_cpu.as_strided((rows, V), (S, 1))
    input = input_cpu.to("cuda")
    output = torch.empty_like(ref, device="cuda")
    s_arg = tl.constexpr(S) if static else S
    kernel = _descriptor_strided_copy[(triton.cdiv(rows, 64), )](input, output, s_arg, ROWS=rows, COLS=V,
                                                                 TRANSPOSE=transpose, num_warps=4, num_stages=1)
    assert (kernel.src.signature["S"] == "constexpr") == static
    ttir = kernel.asm["ttir"]
    if static:
        assert ttir.count("tt.aiu_load") == 1
        assert "tt.load " not in ttir
        assert "cp.async.aiu" in kernel.asm["llir"]
    else:
        assert "tt.load " in ttir
        assert "tt.aiu_load" not in ttir
        assert "cp.async.aiu" not in kernel.asm["llir"]
    torch.testing.assert_close(output.cpu().view(torch.int16), ref.view(torch.int16), rtol=0, atol=0)


@triton.jit
def _descriptor_strided_matmul(a_ptr, b_ptr, c_ptr):
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[32, 128], strides=[160, 1], block_shape=[32, 32])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[32, 128], strides=[192, 1], block_shape=[32, 32])
    acc = tl.zeros((32, 32), dtype=tl.float32)
    for k in range(4):
        a = a_desc.load([0, k * 32])
        b = tl.trans(b_desc.load([0, k * 32]))
        acc = tl.dot(a, b, acc)
    offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(c_ptr + offsets, acc)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_stages", [1, 3])
def test_descriptor_strided_matmul_pipeline(dtype, num_stages):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Strided descriptor AIU loads require capability 8.9")
    generator = torch.Generator(device="cpu").manual_seed(42)
    a_cpu = torch.randint(-3, 4, (32, 160), device="cpu", generator=generator).to(dtype)
    b_cpu = torch.randint(-3, 4, (32, 192), device="cpu", generator=generator).to(dtype)
    ref = a_cpu[:, :128].float() @ b_cpu[:, :128].float().T
    a, b = a_cpu.to("cuda"), b_cpu.to("cuda")
    c = torch.empty((32, 32), dtype=torch.float32, device="cuda")
    kernel = _descriptor_strided_matmul[(1, )](a, b, c, num_warps=4, num_stages=num_stages)
    torch.testing.assert_close(c.cpu().view(torch.int32), ref.view(torch.int32), rtol=0, atol=0)
    assert kernel.asm["ttir"].count("tt.aiu_load") == 2
    assert "tt.load " not in kernel.asm["ttir"]
    assert "cp.async.aiu" in kernel.asm["llir"]
    if num_stages == 3:
        control = _descriptor_strided_matmul.warmup(a, b, c, num_warps=4, num_stages=1, grid=(1, ))
        assert (kernel.asm["ttgir"].count("async_aiu_copy_global_to_local")
                > control.asm["ttgir"].count("async_aiu_copy_global_to_local"))


@pytest.mark.parametrize("S, expect_aiu", [(0, False), (-8, False), (1 << 39, False), ((1 << 39) - 8, True)])
def test_descriptor_strided_compile_time_bounds(S, expect_aiu):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Strided descriptor AIU loads require capability 8.9")
    input = torch.empty((1, ), dtype=torch.float16, device="cuda")
    output = torch.empty_like(input)
    # Compile-only: invalid or huge strides must never be launched.
    kernel = _descriptor_strided_copy.warmup(input, output, tl.constexpr(S), ROWS=2, COLS=128, TRANSPOSE=False,
                                             debug=False, num_warps=4, num_stages=1, grid=(1, ))
    assert kernel.src.signature["S"] == "constexpr"
    ttir = kernel.asm["ttir"]
    if expect_aiu:
        assert ttir.count("tt.aiu_load") == 1
        assert "tt.load " not in ttir
        assert "cp.async.aiu" in kernel.asm["llir"]
    else:
        assert "tt.load " in ttir
        assert "tt.aiu_load" not in ttir
        assert "cp.async.aiu" not in kernel.asm["llir"]
    assert "__assertfail" not in kernel.asm["llir"]


def test_descriptor_strided_alignment_rejected():
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires capability 8.9")
    input = torch.empty((1, ), dtype=torch.float16, device="cuda")
    output = torch.empty_like(input)
    with pytest.raises(triton.CompilationError, match="16-byte aligned"):
        _descriptor_strided_copy.warmup(input, output, tl.constexpr(49), ROWS=2, COLS=128, TRANSPOSE=False, debug=False,
                                        num_warps=4, num_stages=1, grid=(1, ))


@triton.jit
def _host_descriptor_load(
    input_desc,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    blocks_per_row = tl.cdiv(COLS, BLOCK_COLS)
    block_row = pid // blocks_per_row
    block_col = pid % blocks_per_row
    values = input_desc.load([block_row * BLOCK_ROWS, block_col * BLOCK_COLS])
    offsets = (block_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None] * COLS
    offsets += block_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)[None, :]
    tl.store(output_ptr + offsets, values)


def _run_host_descriptor_load(input, block_rows=32, block_cols=32, padding="zero"):
    rows, cols = input.shape
    desc = TensorDescriptor.from_tensor(input, block_shape=[block_rows, block_cols], padding=padding)
    output = torch.empty_like(input)
    grid = (triton.cdiv(rows, block_rows) * triton.cdiv(cols, block_cols), )
    kernel = _host_descriptor_load[grid](desc, output, ROWS=rows, COLS=cols, BLOCK_ROWS=block_rows,
                                         BLOCK_COLS=block_cols)
    torch.testing.assert_close(output, input, atol=0, rtol=0)
    return kernel


def test_host_descriptor_auto_promoted_to_aiu():
    torch.manual_seed(42)
    input = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
    dense_kernel = _run_host_descriptor_load(input)
    assert "tt.aiu_load" in dense_kernel.asm["ttir"]
    assert "tt.load " not in dense_kernel.asm["ttir"]
    assert "cp.async.aiu" in dense_kernel.asm["llir"]

    padded_input = torch.randn((64, 96), dtype=torch.bfloat16, device="cuda")[:, :64]
    padded_kernel = _run_host_descriptor_load(padded_input)
    assert padded_kernel is not dense_kernel
    assert "tt.load " in padded_kernel.asm["ttir"]
    assert "tt.aiu_load" not in padded_kernel.asm["ttir"]
    assert "cp.async.aiu" not in padded_kernel.asm["llir"]


def test_host_descriptor_aiu_promotion_disable(monkeypatch):
    torch.manual_seed(42)
    input = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv("PPU_DISABLE_AIU_PROMOTION", "1")
    disabled_kernel = _run_host_descriptor_load(input)
    assert "tt.load " in disabled_kernel.asm["ttir"]
    assert "tt.aiu_load" not in disabled_kernel.asm["ttir"]
    assert "cp.async.aiu" not in disabled_kernel.asm["llir"]

    monkeypatch.delenv("PPU_DISABLE_AIU_PROMOTION")
    enabled_kernel = _run_host_descriptor_load(input)
    assert "tt.aiu_load" in enabled_kernel.asm["ttir"]
    assert "tt.load " not in enabled_kernel.asm["ttir"]
    assert "cp.async.aiu" in enabled_kernel.asm["llir"]


@pytest.mark.parametrize("dtype,padding,block_rows,block_cols", [
    (torch.float32, "zero", 32, 32),
    (torch.bfloat16, "nan", 32, 32),
    (torch.bfloat16, "zero", 8, 32),
    (torch.bfloat16, "zero", 32, 8),
])
def test_host_descriptor_aiu_promotion_conditions(dtype, padding, block_rows, block_cols):
    torch.manual_seed(42)
    input = torch.randn((64, 64), dtype=dtype, device="cuda")
    kernel = _run_host_descriptor_load(input, block_rows, block_cols, padding)
    assert "tt.load " in kernel.asm["ttir"]
    assert "tt.aiu_load" not in kernel.asm["ttir"]
    assert "cp.async.aiu" not in kernel.asm["llir"]
