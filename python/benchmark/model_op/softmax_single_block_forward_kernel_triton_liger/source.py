# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c，tests/model_op/softmax_single_block_forward_kernel_triton_liger/source.py。
# 修改说明：增加固定公开对照、双来源归属、许可及真实 NOTICE 路径；保留固定 MR 的计算、helper 与 wrapper 正文。
# 公开对照：e44a5fe86d3ee00def43913329e4c4ff70c3b416，src/liger_kernel/ops/softmax.py、utils.py。
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# BSD-2-Clause 全文：../licenses/Liger-Kernel-BSD-2-Clause.txt；真实上游 NOTICE：../licenses/Liger-Kernel-NOTICE.txt。
# 内联 calculate_settings 来自 Unsloth，适用 Apache-2.0；不把该 helper 改标 BSD。
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Apache 全文：../licenses/Unsloth-Apache-2.0.txt。
# 上游适配归属：utils.py incorporates Unsloth code；Modifications made by Yanning Chen, 2024.
# 固定 helper 来源：https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/utils.py#L43
# 修改范围：MR 内联 HIP 检查与设置 heuristic，移动 MAX_FUSED_SIZE、改写错误文本；wrapper 增加 launch override，移除多块及 autograd 路径。
# 只对照选定计算与 helper，不声称上游整文件字节一致；未执行测试，未验收为 CI 实例。
# SPDX-License-Identifier: BSD-2-Clause
# Liger softmax forward, single-block variant — y = exp(x - max(x)) / sum(exp(x - max(x)))
# with one program per row and the whole row resident in one BLOCK_SIZE tile.
# Extracted from Liger-Kernel (src/liger_kernel/ops/softmax.py)
# Repo: https://github.com/linkedin/Liger-Kernel
# Branch: main
# Commit: e44a5fe
# Extracted at: 2026-07-30
#
# Instance: softmax_single_block_forward_kernel_triton_liger
# Kernel: _softmax_single_block_forward_kernel
# DSL: Triton (triton.language)
# Algorithm: Softmax
# Entry point: softmax_single_block_forward
# Trigger: n_cols <= BLOCK_SIZE, with BLOCK_SIZE = next_power_of_2(n_cols) from the
#   upstream calculate_settings heuristic. Because next_power_of_2(n) >= n, that
#   predicate holds for every n_cols the heuristic accepts (n_cols <= 65536), so this
#   is upstream's default softmax path; wider rows are rejected by calculate_settings.
#   This wrapper has a single launch path and always launches
#   _softmax_single_block_forward_kernel.
# Launched kernels: _softmax_single_block_forward_kernel
# Devices: PPU-ZW810E
# Test: test.py
# Bench: bench.py

import torch
import triton
import triton.language as tl

# --- inlined utils (upstream liger_kernel/ops/utils.py) ---

MAX_FUSED_SIZE = 65536


def calculate_settings(n):
    """Upstream heuristic: BLOCK_SIZE must cover a whole row; num_warps grows with it.

    The returned num_warps is only a default — the wrapper accepts an override so a
    bench can sweep it (the upstream values were tuned on NVIDIA hardware).
    """
    BLOCK_SIZE = triton.next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(f"Cannot launch Triton kernel since n = {n} exceeds {MAX_FUSED_SIZE}.")
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 16 if torch.version.hip is not None else 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


@triton.jit
def _softmax_single_block_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass safe softmax over one row: load, row max, exp, row sum, divide, store.

    The whole row lives in one BLOCK_SIZE tile, so the max and the sum are plain
    intra-tile reductions and X is read exactly once. Masked lanes load -inf so they
    contribute neither to the max nor to the denominator.
    """
    row_id = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x = tl.load(X_ptr + row_id * X_row_stride + offs, mask=mask, other=-float("inf"), cache_modifier=".ca")
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    d = tl.sum(e, axis=0)
    y = e / d
    tl.store(Y_ptr + row_id * Y_row_stride + offs, y, mask=mask, cache_modifier=".cs")


def softmax_single_block_forward(x, num_warps=None, num_stages=None):
    """Launch _softmax_single_block_forward_kernel over the last dim of x.

    Returns (Y, BLOCK_SIZE, num_warps). num_warps / num_stages default to the upstream
    heuristic value (num_stages left to the compiler) and exist so a bench can sweep them.
    """
    *batch, n_cols = x.shape
    x2d = x.contiguous().view(-1, n_cols)
    n_rows = x2d.shape[0]

    BLOCK_SIZE, default_warps = calculate_settings(n_cols)
    if num_warps is None:
        num_warps = default_warps
    # The single-block dispatch predicate from upstream _softmax_forward.
    assert n_cols <= BLOCK_SIZE, "single-block softmax requires the row to fit one tile"

    y2d = torch.empty_like(x2d)
    launch_kwargs = {} if num_stages is None else {"num_stages": num_stages}

    _softmax_single_block_forward_kernel[(n_rows, )](
        y2d,
        y2d.stride(0),
        x2d,
        x2d.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        **launch_kwargs,
    )
    return y2d.view(*batch, n_cols), BLOCK_SIZE, num_warps
