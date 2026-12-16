import pytest
import torch

import triton
import triton.language as tl

PPUDriver = pytest.importorskip("triton.backends.ppu.driver").PPUDriver
ppu = pytest.importorskip("triton.language.extra.ppu")


@triton.jit
def _exchange(counter, words, output, N: tl.constexpr):
    rank = tl.program_id(0)
    size = tl.num_programs(0)
    lane = tl.arange(0, 128)
    step = tl.where(rank == 0, 2147483647 - (size - 2), 1)
    for t in range(N):
        tag = t + 1
        data = (tag.to(tl.int64) << 32) | (rank * 128 + lane).to(tl.int64)
        tl.atomic_store(words + rank * 128 + lane, data, sem="relaxed", scope="sys")
        ppu.grid_sync(counter.to(tl.int64), step)
        ptr = words + (rank + 1) % size * 128 + lane
        snap = tl.atomic_load(ptr, sem="relaxed", scope="sys")
        # Exercise both the matching and retry paths with the same addresses.
        old = tl.where(lane % 2 == 0, snap, 0)
        found = ppu.wait_tag(ptr.to(tl.int64), old, tag)
        tl.store(output + (t * size + rank) * 128 + lane, found)
        ppu.grid_sync(counter.to(tl.int64), step)


@pytest.mark.parametrize("blocks", [2, 5, 32])
def test_grid_exchange(blocks):
    if not PPUDriver.is_active():
        pytest.skip("requires PPU")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    words = torch.zeros((blocks, 128), dtype=torch.int64, device="cuda")
    out = torch.empty((64, blocks, 128), device="cuda", dtype=torch.int64)
    _exchange[(blocks, )](counter, words, out, out.shape[0], num_warps=4, launch_cooperative_grid=True)
    payload = torch.arange(blocks * 128).view(blocks, 128).roll(-1, 0)
    tags = torch.arange(1, out.shape[0] + 1) << 32
    assert torch.equal(out.cpu(), tags[:, None, None] | payload)
    assert counter.item() == 0
