import os
import subprocess
import sys

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_ppu, is_ppu_0010, is_ppu_0015

pytestmark = pytest.mark.skipif(not (is_ppu_0010() or is_ppu_0015()), reason="Requires PPU1.0 or PPU1.5")


class _AIULimitation(RuntimeError):
    pass


@triton.jit(do_not_specialize=["trips"])
def _gemm(A, B, C, trips):
    acc = tl.zeros((32, 32), tl.float32)
    for i in range(0, trips):
        offset = (trips - 1 - i) * 32
        a_ptr = tl.make_block_ptr(A, (32, 64), (64, 1), (0, offset), (32, 32), (1, 0))
        b_ptr = tl.make_block_ptr(B, (64, 32), (32, 1), (offset, 0), (32, 32), (1, 0))
        acc = tl.dot(tl.aiu_load(a_ptr), tl.aiu_load(b_ptr), acc)
    offs = tl.arange(0, 32)
    tl.store(C + offs[:, None] * 32 + offs[None, :], acc)


def _run_gemm(trips, num_stages):
    trips, num_stages = int(trips), int(num_stages)
    generator = torch.Generator().manual_seed(7)
    a_cpu = torch.randint(-2, 3, (32, 64), dtype=torch.int32, generator=generator)
    b_cpu = torch.randint(-2, 3, (64, 32), dtype=torch.int32, generator=generator)
    expected = (a_cpu[:, :trips * 32] @ b_cpu[:trips * 32, :]).to(torch.float32)
    a = a_cpu.to(device="cuda", dtype=torch.float16)
    b = b_cpu.to(device="cuda", dtype=torch.float16)
    c = torch.empty((32, 32), device="cuda", dtype=torch.float32)
    kernel = _gemm[(1, )](a, b, c, trips, num_warps=4, num_stages=num_stages)
    assert kernel.asm["ttir"].count("tt.aiu_load") == 2
    assert "cp.async.aiu" in kernel.asm["llir"]
    print("AIU_GEMM_COMPILED", flush=True)
    torch.cuda.synchronize()
    assert torch.equal(c.cpu().view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("trips", [0, 1], ids=["zero_trip", "one_trip"])
@pytest.mark.xfail(is_ppu() and torch.cuda.get_device_capability() < (9, 0), strict=True, raises=_AIULimitation,
                   reason="Descending AIU prologue is not predicated for short runtime loops")
def test_aiu_descending_short_loop(trips):
    num_stages = trips + 2
    # An illegal device access must not poison the pytest process.
    command = [sys.executable, os.path.abspath(__file__), str(trips), str(num_stages)]
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=120, start_new_session=True)
    except subprocess.TimeoutExpired:
        pytest.fail("AIU GEMM subprocess timed out")
    output = run.stdout + run.stderr
    if run.returncode and "AIU_GEMM_COMPILED" in run.stdout and "hggcErrorIllegalAddress" in run.stderr:
        raise _AIULimitation(output)
    assert run.returncode == 0, output


if __name__ == "__main__":
    _run_gemm(*sys.argv[1:])
