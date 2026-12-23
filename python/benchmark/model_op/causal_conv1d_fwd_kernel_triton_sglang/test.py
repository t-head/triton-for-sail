# SPDX-License-Identifier: Apache-2.0
# 修改说明：仅增加固定来源、许可路径与修改通知，保留固定 MR 测试正文。
# 固定收录提交：a790a381535d6495b71433972f55d78ef5f2d33c
# 许可全文：../licenses/Apache-2.0.txt；适配内核归属见 source.py 与 ../NOTICE。
# 本实例未验收为 CI 默认实例；收录不表示测试已执行。
import pytest
import torch
import torch.nn.functional as F
# 本地 lint 兼容修改：拆分导入，保持导入及路径初始化顺序。
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from source import PAD_SLOT_ID, causal_conv1d_fn

TARGET_KERNEL = "_causal_conv1d_fwd_kernel"


def reference_causal_conv1d(x, weight, bias=None, activation=None):
    """Reference: PyTorch causal conv1d via F.conv1d with left-padding.
    x: (dim, seq_len), weight: (dim, width), bias: (dim,)
    """
    dim, seq_len = x.shape
    _, width = weight.shape
    x_3d = x.unsqueeze(0)
    x_padded = F.pad(x_3d, (width - 1, 0))
    w = weight.unsqueeze(1)
    output = F.conv1d(x_padded, w, bias=bias, groups=dim)
    output = output.squeeze(0)
    if activation in ["silu", "swish"]:
        output = output * torch.sigmoid(output)
    return output


class TestCausalConv1d:
    @pytest.mark.parametrize("dim,seq_len,width,has_bias,activation", [
        (256, 16, 4, False, None),
        (256, 64, 4, True, "silu"),
        (512, 32, 3, False, "silu"),
        (512, 64, 4, True, None),
        (2048, 16, 2, True, "silu"),
    ])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_causal_conv1d_fn_single_seq(self, dim, seq_len, width, has_bias, activation, dtype):
        torch.manual_seed(42)
        device = "cuda"

        # channel-last layout: stride = (1, dim)
        x = torch.randn(dim, seq_len, dtype=dtype, device=device).contiguous()
        x = x.t().contiguous().t()  # stride is (1, dim)

        weight = torch.randn(dim, width, dtype=dtype, device=device).contiguous()
        bias = torch.randn(dim, dtype=dtype, device=device) if has_bias else None

        num_cache_lines = 4
        conv_states = torch.zeros(num_cache_lines, dim, width - 1, dtype=dtype, device=device)
        query_start_loc = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        seq_lens_cpu = [seq_len]
        cache_indices = torch.tensor([1], dtype=torch.int32, device=device)
        has_initial_state = torch.tensor([False], dtype=torch.bool, device=device)

        out_triton = causal_conv1d_fn(
            x=x.clone(),
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            seq_lens_cpu=seq_lens_cpu,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=PAD_SLOT_ID,
        )
        out_ref = reference_causal_conv1d(x, weight, bias=bias, activation=activation)
        atol = 5e-2 if dtype == torch.bfloat16 else 5e-3
        rtol = 5e-2 if dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(out_triton.float(), out_ref.float(), atol=atol, rtol=rtol)

    @pytest.mark.parametrize("batch,dim,seqlen,width,has_bias,activation", [
        (2, 256, 17, 4, True, "silu"),
        (3, 384, 9, 3, False, None),
    ])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_causal_conv1d_fn_continuous_batching(self, batch, dim, seqlen, width, has_bias, activation, dtype):
        torch.manual_seed(123)
        device = "cuda"
        cu_seqlen = batch * seqlen

        x = torch.randn(dim, cu_seqlen, dtype=dtype, device=device).contiguous()
        x = x.t().contiguous().t()
        weight = torch.randn(dim, width, dtype=dtype, device=device).contiguous()
        bias = torch.randn(dim, dtype=dtype, device=device) if has_bias else None
        conv_states = torch.zeros(batch + 1, dim, width - 1, dtype=dtype, device=device)
        query_start_loc = torch.arange(
            0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device=device)
        seq_lens_cpu = [seqlen] * batch
        cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
        has_initial_state = torch.zeros(batch, dtype=torch.bool, device=device)

        out_triton = causal_conv1d_fn(
            x=x.clone(),
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            seq_lens_cpu=seq_lens_cpu,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=PAD_SLOT_ID,
        )
        refs = []
        for batch_idx in range(batch):
            start = batch_idx * seqlen
            end = start + seqlen
            refs.append(reference_causal_conv1d(
                x[:, start:end], weight, bias=bias, activation=activation))
        out_ref = torch.cat(refs, dim=1)
        atol = 5e-2 if dtype == torch.bfloat16 else 5e-3
        rtol = 5e-2 if dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(out_triton.float(), out_ref.float(), atol=atol, rtol=rtol)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
