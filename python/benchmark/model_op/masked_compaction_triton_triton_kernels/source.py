# SPDX-License-Identifier: MIT
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# 实例：masked_compaction_triton_triton_kernels
# 内核：_masked_compaction
# DSL：Triton (triton.language)
# 算法：Masked Compaction
# 原设备元数据：PPU-ZW810E, NVIDIA Blackwell 数据中心卡；不表示设备兼容或 CI 验收。
# 原测试/基准元数据：test_compaction.py / bench_compaction.py
# 原来源声明：triton-ppu-dev/triton_kernels（未给历史 SHA）。
# 固定收录：ppu_test_org/triton-perf @ a790a381535d6495b71433972f55d78ef5f2d33c
# 原路径：tests/model_op/masked_compaction_triton_triton_kernels/source.py
# 公开对照：triton-lang/triton @ a1afb13b3be67593717bad636d18d5ac70ecd857
# 许可全文：../licenses/Triton-Tutorial-MIT.txt；内部新增适配另适用仓库根 MIT。
# 修改通知：补具体版权、许可与固定来源，中文化说明；保留固定 MR 执行正文。
"""从公开 triton_kernels 提取的逐行 bitmask 稳定左压缩内核及本地 wrapper。

公开对照路径：
  python/triton_kernels/triton_kernels/compaction_details/_masked_compaction.py
  python/triton_kernels/triton_kernels/compaction.py
该对照不是历史提取 SHA；内核计算正文人工逐行一致，整文件不是字节一致。
本地 wrapper 增加一维 bitmask 的 unsqueeze、K 向上取整和显式 num_warps，
不保留公开 Tensor 包装对象的 storage.data 分支。

输入 yv/yi 为 (B,K)，bitmask 为每行的一个或多个32位整数；保留位对应元素
保持左到右顺序，丢弃位置写 sentinel。原 wrapper 只取整 constexpr，没有真正
padding 或边界 mask；非2的幂 K 会改变行偏移并可能越界，不能声称任意 K 安全。
保留原行连续布局、合法 index 和可访问 bitmask 的前提，不扩大调度/设备保证。
"""

import torch

import triton

import triton.language as tl


@triton.jit
def _masked_compaction(Yv, Yi, BitMask, stride_bm, stride_bn, RetYv, RetYi, sentinel, K: tl.constexpr):
    pid_m = tl.program_id(0)
    yv = tl.load(Yv + pid_m * K + tl.arange(0, K))
    yi = tl.load(Yi + pid_m * K + tl.arange(0, K))
    div = yi // 32
    rem = yi % 32
    active_bits = (tl.load(BitMask + pid_m * stride_bm + div * stride_bn) >> rem) & 1
    exc_cumsum = tl.cumsum(active_bits, 0) - active_bits
    active_flags = active_bits.to(tl.int1)
    rev_arange = tl.where(active_flags, 0, K - 1 - tl.arange(0, K))
    write_indx = exc_cumsum + rev_arange
    yv = tl.where(active_flags, yv, sentinel)
    yi = tl.where(active_flags, yi, sentinel)
    tl.store(RetYv + pid_m * K + write_indx, yv)
    tl.store(RetYi + pid_m * K + write_indx, yi)


def compaction(yv, yi, bitmask, sentinel=-1, num_warps=4):
    """分配两个输出并启动原内核；不增加非2的幂 K 支持。"""
    B, K = yi.shape
    ret_yv = torch.empty_like(yv)
    ret_yi = torch.empty_like(yi)

    if bitmask.dim() == 1:
        bitmask_2d = bitmask.unsqueeze(-1)
    else:
        bitmask_2d = bitmask

    grid = (B, )
    # 仅将 constexpr 向上取整；原代码不实际补齐张量或增加边界 mask。
    K_constexpr = triton.next_power_of_2(K)

    _masked_compaction[grid](
        yv,
        yi,
        bitmask_2d,
        bitmask_2d.stride(0),
        bitmask_2d.stride(1),
        ret_yv,
        ret_yi,
        sentinel,
        K=K_constexpr,
        num_warps=num_warps,
    )
    return ret_yv, ret_yi
