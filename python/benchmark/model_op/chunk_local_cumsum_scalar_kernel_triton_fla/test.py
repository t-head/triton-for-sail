# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/chunk_local_cumsum_scalar_kernel_triton_fla/test.py。
# 修改说明：仅增加固定来源、公开授权与许可路径，保留测试正文、参数和容差；未执行测试。
# 本测试为已获公开授权的内部新增代码，适用仓库根 MIT LICENSE。
# 所测 FLA 内核的 MIT 全文见 ../licenses/flash-linear-attention-MIT.txt。
"""Correctness test for chunk_local_cumsum_scalar_kernel (FLA chunk-local prefix sum).

The kernel restarts the prefix sum at every multiple of BT. The reference below is a
plain reshape + torch.cumsum, which is exactly the definition.

Three properties are checked:
  1. forward, reverse and scaled variants all match the torch reference, including a T
     that is NOT a multiple of BT (the block pointer's boundary_check is the only thing
     keeping the ragged final chunk in range);
  2. reverse really is `total - prefix + self` -- i.e. the suffix sum within the chunk;
  3. the output is invariant to num_warps, which is the axis upstream autotunes
     (cumsum.py:24-31). tl.cumsum reassociates with the tile's warp layout, so this is
     a numerical, not bitwise, invariance.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from source import chunk_local_cumsum_scalar

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_KERNEL = "chunk_local_cumsum_scalar_kernel"


def reference(g, chunk_size, reverse=False, scale=None):
    """[B, T, H] -> chunk-local prefix (or suffix) sum, fp32."""
    B, T, H = g.shape
    x = g.to(torch.float32)
    out = torch.empty_like(x)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        blk = x[:, start:end, :]
        out[:, start:end, :] = blk.flip(1).cumsum(1).flip(1) if reverse else blk.cumsum(1)
    if scale is not None:
        out = out * scale
    return out


def run_case(B, T, H, chunk_size, seed=0):
    torch.manual_seed(seed)
    g = -torch.rand(B, T, H, device=DEVICE, dtype=torch.float32) * 0.1

    for reverse, scale in ((False, None), (True, None), (False, 0.5)):
        ref = reference(g, chunk_size, reverse=reverse, scale=scale)
        got = chunk_local_cumsum_scalar(g, chunk_size, reverse=reverse, scale=scale)
        torch.cuda.synchronize()
        err = (got - ref).abs().max().item()
        ok = torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
        print(f"B={B} T={T} H={H} BT={chunk_size} reverse={int(reverse)} "
              f"scale={scale}  max_err={err:.2e}  {'PASS' if ok else 'FAIL'}")
        assert ok, "chunk-local cumsum does not match the reference"

    base = chunk_local_cumsum_scalar(g, chunk_size)
    torch.cuda.synchronize()
    for nw in (1, 2, 8):
        alt = chunk_local_cumsum_scalar(g, chunk_size, num_warps=nw)
        torch.cuda.synchronize()
        # tl.cumsum's summation order follows the tile's warp layout and fp32 addition
        # is not associative, so this is invariance up to reassociation, not bitwise.
        assert torch.allclose(alt, base, atol=1e-5,
                              rtol=1e-5), (f"num_warps={nw} changed the output beyond reassociation")
    print("  num_warps invariance PASS (up to fp32 reassociation)")


def test_chunk_local_cumsum_scalar():
    run_case(4, 2048, 16, 64)  # FLA benchmark shape B4_T2048_H16, production BT=64
    run_case(8, 1024, 8, 64)  # smallest FLA benchmark shape -> lowest occupancy
    run_case(2, 1000, 4, 64)  # T not a multiple of BT -> ragged final chunk


if __name__ == "__main__":
    test_chunk_local_cumsum_scalar()
    print("all tests passed")
