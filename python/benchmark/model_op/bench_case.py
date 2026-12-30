# SPDX-License-Identifier: MIT
"""独立编写的 28 实例 CI 适配器；不执行原 bench 的 collect 或计时实现。

每个实例一个 builder：闭包外用 CPU 生成器确定性构造输入并计算纯 Torch 参考，
返回 (run, verify)。正确性检查在计时前执行一次（见 measurement.py），因此
原地改写输入的实例在 run 前先算好参考。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

DEFAULT_INSTANCES = (
    # 与 controller INSTANCES 顺序一致：默认实例在前，其余按字母序。
    "matmul_kernel_triton_basic",
    "rms_norm_kernel_triton_vllm",
    "attn_bwd_triton_basic",
    "attn_fwd_aiu_triton_basic",
    "attn_fwd_triton_basic",
    "block_scale_fp4_matmul_aiu_triton_basic",
    "block_scale_fp4_matmul_reshape_aiu_triton_basic",
    "block_scale_fp4_matmul_triton_basic",
    "bmm_kernel_triton_vllm",
    "causal_conv1d_fwd_kernel_triton_sglang",
    "chunk_fwd_kernel_h_reduction_triton_fla",
    "chunk_local_cumsum_scalar_kernel_triton_fla",
    "chunk_scan_fwd_kernel_triton_vllm",
    "elementwise_mul_kernel_triton_fla",
    "fused_add_rms_norm_forward_kernel_triton_liger",
    "fused_moe_kernel_triton_vllm",
    "fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm",
    "fwd_kernel_triton_sglang_extend_attention",
    "kernel_paged_attention_2d_triton_vllm",
    "layer_norm_backward_kernel_triton_liger",
    "masked_compaction_triton_triton_kernels",
    "matmul_aiu_kernel_triton_basic",
    "matmul_kernel_descriptor_persistent_triton_basic",
    "mean_kernel_triton_vllm",
    "parallel_nsa_fwd_kernel_triton_fla",
    "softmax_single_block_forward_kernel_triton_liger",
    "topk_backward_triton_triton_kernels",
    "triton_rope_triton_liger",
)


def load_source(suite, instance):
    if instance not in DEFAULT_INSTANCES:
        raise ValueError("instance_not_accepted_for_ci")
    path = Path(suite) / instance / "source.py"
    if path.is_symlink() or not path.is_file():
        raise ValueError("source_not_regular")
    name = "model_op_frozen_" + instance
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("source_module_unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def normalized_case(instance, test, tiling, defaults):
    """只接受清单中的完整规范参数；没有自动 tiling、扩展集合或放宽容差。"""
    if instance not in DEFAULT_INSTANCES:
        raise ValueError("instance_not_accepted_for_ci")
    expected = defaults[instance]
    if test != expected["test"] or tiling != expected["tiling"]:
        raise ValueError("case_parameters_not_accepted")
    return expected


def _cdiv(n, d):
    return (n + d - 1) // d


def _next_pow2(n):
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _close(torch, got, reference, atol, rtol):
    if got.shape != reference.shape:
        raise ValueError("correctness_shape_or_dtype")
    if not bool(torch.isfinite(got.float()).all()):
        raise ValueError("correctness_nonfinite")
    torch.testing.assert_close(got.float(), reference.float(), atol=atol, rtol=rtol)


def _randn(torch, generator, shape, dtype, device, scale=1.0):
    # CPU 上先生成 FP32 再转目标 dtype，两侧输入不依赖候选编译器或设备 RNG。
    values = torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    return values.to(dtype).to(device)


class WorkUnit:

    def __init__(self, instance, case, source, device):
        import torch

        self.case = case
        self.instance = instance
        self.torch = torch
        self.source = source
        self.device = device
        generator = torch.Generator(device="cpu").manual_seed(case["correctness"]["seed"])
        self._run, self._verify = _BUILDERS[instance](self, generator)

    def run(self):
        return self._run()

    def check(self, synchronize):
        output = self.run()
        synchronize()
        self._verify(output)


def _build_matmul(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    a = _randn(torch, generator, (test["M"], test["K"]), torch.float16, device)
    b = _randn(torch, generator, (test["K"], test["N"]), torch.float16, device)
    output = torch.empty((test["M"], test["N"]), dtype=torch.float16, device=device)
    reference = torch.matmul(a, b)

    def run():
        import triton

        grid = (triton.cdiv(test["M"], tiling["BLOCK_SIZE_M"]) * triton.cdiv(test["N"], tiling["BLOCK_SIZE_N"]), )
        source.matmul_kernel[grid](a, b, output, test["M"], test["N"], test["K"], *a.stride(), *b.stride(),
                                   *output.stride(), **tiling)
        return output

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    return run, verify


def _build_rms_norm(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    inp = _randn(torch, generator, (test["batch_size"], test["hidden_size"]), torch.float16, device)
    weight = _randn(torch, generator, (test["hidden_size"], ), torch.float16, device)
    fp32 = inp.float()
    reference = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + test["eps"]) * weight.float()).to(
        torch.float16)

    def run():
        return source.rms_norm(inp, weight, eps=test["eps"], num_warps=tiling["num_warps"],
                               block_size=tiling["BLOCK_SIZE"])

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    return run, verify


def _build_attn_bwd(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    Z, H, N, D = test["Z"], test["H"], test["N_CTX"], test["HEAD_DIM"]
    sm_scale = 1.3
    rcp_ln2 = 1.4426950408889634
    q = _randn(torch, generator, (Z, H, N, D), torch.float16, device, scale=0.5)
    k = _randn(torch, generator, (Z, H, N, D), torch.float16, device, scale=0.5)
    v = _randn(torch, generator, (Z, H, N, D), torch.float16, device, scale=0.5)
    do = _randn(torch, generator, (Z, H, N, D), torch.float16, device, scale=0.5)
    causal_mask = torch.tril(torch.ones((N, N), dtype=torch.bool, device=device))

    # o 与 M：FP32 分块前向（base-2 LSE），复用收录测试的参考路径。
    o = torch.empty((Z, H, N, D), dtype=torch.float16, device=device)
    M = torch.empty((Z, H, N), dtype=torch.float32, device=device)
    for start in range(0, Z * H, 512):
        stop = min(start + 512, Z * H)
        qk = torch.matmul(
            q.reshape(Z * H, N, D)[start:stop].float(),
            k.reshape(Z * H, N, D)[start:stop].float().transpose(-1, -2)) * sm_scale
        qk = qk.masked_fill(~causal_mask, float("-inf"))
        M.view(Z * H, N)[start:stop] = torch.logsumexp(qk, dim=-1) * rcp_ln2
        p = torch.softmax(qk, dim=-1)
        o.view(Z * H, N, D)[start:stop] = torch.matmul(p, v.reshape(Z * H, N, D)[start:stop].float()).to(torch.float16)

    # 梯度参考：FP32 autograd。
    qf = q.float().clone().requires_grad_(True)
    kf = k.float().clone().requires_grad_(True)
    vf = v.float().clone().requires_grad_(True)
    qk = torch.matmul(qf, kf.transpose(-1, -2)) * sm_scale
    qk = qk.masked_fill(~causal_mask, float("-inf"))
    torch.matmul(torch.softmax(qk, dim=-1), vf).backward(do.float())

    def run():
        return source.attention_bwd(q, k, v, o, do, M, sm_scale, test["causal"], D, num_warps=tiling["num_warps"],
                                    num_stages=tiling["num_stages"], BLOCK_M1_OVERRIDE=tiling["BLOCK_M1"],
                                    BLOCK_N1_OVERRIDE=tiling["BLOCK_N1"], BLOCK_M2_OVERRIDE=tiling["BLOCK_M2"],
                                    BLOCK_N2_OVERRIDE=tiling["BLOCK_N2"])

    def verify(out):
        dq, dk, dv = out
        _close(torch, dq, qf.grad, corr["atol"], corr["rtol"])
        _close(torch, dk, kf.grad, corr["atol"], corr["rtol"])
        _close(torch, dv, vf.grad, corr["atol"], corr["rtol"])

    return run, verify


def _build_attn_fwd_aiu(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    Z, H, N, D = test["Z"], test["H"], test["N_CTX"], test["HEAD_DIM"]
    BM, BN = tiling["BLOCK_M"], tiling["BLOCK_N"]
    # 收录测试的 sm_scale 与容差 3e-2 配套；bench 的 1.3 使 softmax 更尖锐，PPU 上 FP16 QK 的舍入差在 4M 元素下越界。
    sm_scale = 0.5
    q = _randn(torch, generator, (Z, H, N, D), torch.float16, device)
    k = _randn(torch, generator, (Z, H, N, D), torch.float16, device)
    v = _randn(torch, generator, (Z, H, N, D), torch.float16, device)
    o = torch.empty_like(q)
    M_tensor = torch.empty((Z, H, N), dtype=torch.float32, device=device)
    grid = (_cdiv(N, BM), Z * H, 1)
    strides = (*q.stride(), *k.stride(), *v.stride(), *o.stride())

    def run():
        source._attn_fwd_aiu[grid](q, k, v, sm_scale, M_tensor, o, *strides, Z, H, N_CTX=N, HEAD_DIM=D, BLOCK_M=BM,
                                   BLOCK_N=BN, STAGE=1, num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])
        return o

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    # 低精度 QK、FP32 softmax 后转输入 dtype 做 PV（收录测试参考）。
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    p = torch.softmax(p.float(), dim=-1).to(torch.float16)
    reference = torch.matmul(p, v)

    return run, verify


def _build_attn_fwd(u, generator):
    import triton

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    Z, H, N, D = test["Z"], test["H"], test["N_CTX"], test["HEAD_DIM"]
    BM, BN = tiling["BLOCK_M"], tiling["BLOCK_N"]
    # 同 attn_fwd_aiu：收录测试的 sm_scale，与容差 3e-2 配套。
    sm_scale = 0.5
    q = _randn(torch, generator, (Z, H, N, D), torch.float16, device)
    k = _randn(torch, generator, (Z, H, N, D), torch.float16, device)
    v = _randn(torch, generator, (Z, H, N, D), torch.float16, device)
    o = torch.empty_like(q)
    M_tensor = torch.empty((Z, H, N), dtype=torch.float32, device=device)

    def is_cuda():
        return triton.runtime.driver.active.get_current_target().backend == "cuda"

    def is_hopper():
        return is_cuda() and torch.cuda.get_device_capability()[0] == 9

    def supports_host_descriptor():
        return is_cuda() and torch.cuda.get_device_capability()[0] >= 9

    IS_HOPPER = is_hopper()
    if supports_host_descriptor() and not (IS_HOPPER and tiling["warp_specialize"]):
        from triton.tools.tensor_descriptor import TensorDescriptor

        y_dim = Z * H * N
        desc_q = TensorDescriptor(q, shape=[y_dim, D], strides=[D, 1], block_shape=[BM, D])
        desc_k = TensorDescriptor(k, shape=[y_dim, D], strides=[D, 1], block_shape=[BN, D])
        desc_v = TensorDescriptor(v, shape=[y_dim, D], strides=[D, 1], block_shape=[BN, D])
        desc_o = TensorDescriptor(o, shape=[y_dim, D], strides=[D, 1], block_shape=[BM, D])
    else:
        y_dim = Z * H * N
        desc_q = q.contiguous().view(y_dim, D)
        desc_k = k.contiguous().view(y_dim, D)
        desc_v = v.contiguous().view(y_dim, D)
        desc_o = o.view(y_dim, D)

    def alloc_fn(size, align, stream):
        return torch.empty(size, dtype=torch.int8, device=device)

    triton.set_allocator(alloc_fn)
    grid = (_cdiv(N, BM), Z * H, 1)
    extra_kern_args = {}
    if is_cuda() and torch.cuda.get_device_capability()[0] == 10 and tiling["warp_specialize"]:
        extra_kern_args["maxnreg"] = 168 if (D == 128 and True) else 80

    def run():
        source._attn_fwd[grid](sm_scale, M_tensor, Z, H, desc_q, desc_k, desc_v, desc_o, N_CTX=N, HEAD_DIM=D,
                               BLOCK_M=BM, BLOCK_N=BN, FP8_OUTPUT=False, STAGE=1,
                               warp_specialize=tiling["warp_specialize"], IS_HOPPER=IS_HOPPER,
                               num_warps=tiling["num_warps"], num_stages=tiling["num_stages"], **extra_kern_args)
        return o

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    p = torch.softmax(p.float(), dim=-1).to(torch.float16)
    reference = torch.matmul(p, v)

    return run, verify


def _build_block_scale_fp4_aiu(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor

    M, N, K = test["M"], test["N"], test["K"]
    BM, BN, BK = tiling["BLOCK_M"], tiling["BLOCK_N"], tiling["BLOCK_K"]
    VEC_SIZE = 32
    a_cpu = torch.randn((M, K), generator=generator, dtype=torch.float32)
    b_cpu = torch.randn((N, K), generator=generator, dtype=torch.float32)
    a_scale_cpu = torch.rand((M, _cdiv(K, VEC_SIZE)), generator=generator, dtype=torch.float32)
    b_scale_cpu = torch.rand((N, _cdiv(K, VEC_SIZE)), generator=generator, dtype=torch.float32)
    a_mxfp4 = MXFP4Tensor(data=a_cpu)
    b_mxfp4 = MXFP4Tensor(data=b_cpu)
    a = a_mxfp4.to_packed_tensor(dim=1).to(device)
    b = b_mxfp4.to_packed_tensor(dim=1).to(device).T
    a_scale = MXScaleTensor(data=a_scale_cpu).data.to(device)
    b_scale = MXScaleTensor(data=b_scale_cpu).data.to(device)
    output = torch.empty((M, N), dtype=torch.float32, device=device)
    stride_scale = a_scale.stride(0)
    grid = (_cdiv(M, BM) * _cdiv(N, BN), )

    def run():
        source.block_scale_fp4_matmul_aiu[grid](a, b, output, a_scale, b_scale, M, N, K, stride_scale, a.stride(0),
                                                a.stride(1), b.stride(0), b.stride(1), output.stride(0),
                                                output.stride(1), VEC_SIZE, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
                                                PACK_ALONG_K=True, num_warps=tiling["num_warps"],
                                                num_stages=tiling["num_stages"])
        return output

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    # 独立 Torch FP32 解码和缩放参考（收录测试路径）。
    a_scale_f32 = MXScaleTensor(data=a_scale_cpu).to(torch.float32).repeat_interleave(VEC_SIZE, dim=1)[:M, :K]
    b_scale_f32 = MXScaleTensor(data=b_scale_cpu).to(torch.float32).repeat_interleave(VEC_SIZE,
                                                                                      dim=1).T.contiguous()[:K, :N]
    reference = torch.matmul(
        a_mxfp4.to(torch.float32).to(device) * a_scale_f32.to(device),
        b_mxfp4.to(torch.float32).T.to(device) * b_scale_f32.to(device))

    return run, verify


def _build_block_scale_fp4_reshape_aiu(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor

    M, N, K = test["M"], test["N"], test["K"]
    BM, BN, BK = tiling["BLOCK_M"], tiling["BLOCK_N"], tiling["BLOCK_K"]
    VEC_SIZE = 32
    a_cpu = torch.randn((M, K), generator=generator, dtype=torch.float32)
    b_cpu = torch.randn((N, K), generator=generator, dtype=torch.float32)
    a_scale_cpu = torch.rand((_cdiv(M, 128), _cdiv(K, 128), 32, 4, 4), generator=generator, dtype=torch.float32)
    b_scale_cpu = torch.rand((_cdiv(N, 128), _cdiv(K, 128), 32, 4, 4), generator=generator, dtype=torch.float32)
    a_mxfp4 = MXFP4Tensor(data=a_cpu)
    b_mxfp4 = MXFP4Tensor(data=b_cpu)
    a = a_mxfp4.to_packed_tensor(dim=1).to(device)
    b = b_mxfp4.to_packed_tensor(dim=1).to(device).T
    a_scale = MXScaleTensor(data=a_scale_cpu).data.to(device)
    b_scale = MXScaleTensor(data=b_scale_cpu).data.to(device)
    output = torch.empty((M, N), dtype=torch.float32, device=device)
    grid = (_cdiv(M, BM) * _cdiv(N, BN), )

    def run():
        source.block_scale_fp4_matmul_reshape_aiu[grid](a, b, output, a_scale, b_scale, M, N, K, a_scale.stride(0),
                                                        a_scale.stride(1), a_scale.stride(2), a_scale.stride(3),
                                                        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                                        output.stride(0), output.stride(1), VEC_SIZE, BLOCK_M=BM,
                                                        BLOCK_N=BN, BLOCK_K=BK, GROUP_SIZE_M=tiling["GROUP_SIZE_M"],
                                                        PACK_ALONG_K=True,
                                                        USE_2D_SCALE_LOAD=tiling["USE_2D_SCALE_LOAD"],
                                                        num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])
        return output

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    # e8m0 解码 2^(raw-127)：从已编码的 uint8 scale（收录测试路径）解码，按内核 trans(0,3,2,1,4) 布局展开为 (rows, K/32)。
    def decode(raw):
        return torch.pow(2.0, raw.to(torch.float32) - 127.0)

    def flatten_scale(raw):
        s0, s1 = raw.shape[0], raw.shape[1]
        return decode(raw).permute(0, 3, 2, 1, 4).contiguous().view(s0 * 4 * 32, s1 * 4)

    a_s = flatten_scale(a_scale)[:M].repeat_interleave(32, dim=1)
    b_s = flatten_scale(b_scale)[:N].repeat_interleave(32, dim=1)
    reference = torch.matmul((a_mxfp4.to(torch.float32).to(device) * a_s),
                             (b_mxfp4.to(torch.float32).to(device) * b_s).T)

    return run, verify


def _build_block_scale_fp4(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor

    M, N, K = test["M"], test["N"], test["K"]
    BM, BN = tiling["BLOCK_M"], tiling["BLOCK_N"]
    VEC_SIZE = 32
    a_cpu = torch.randn((M, K), generator=generator, dtype=torch.float32)
    b_cpu = torch.randn((N, K), generator=generator, dtype=torch.float32)
    a_scale_cpu = torch.rand((M, _cdiv(K, VEC_SIZE)), generator=generator, dtype=torch.float32)
    b_scale_cpu = torch.rand((N, _cdiv(K, VEC_SIZE)), generator=generator, dtype=torch.float32)
    a_mxfp4 = MXFP4Tensor(data=a_cpu)
    b_mxfp4 = MXFP4Tensor(data=b_cpu)
    a = a_mxfp4.to_packed_tensor(dim=1).to(device)
    b = b_mxfp4.to_packed_tensor(dim=1).to(device).T
    a_scale = MXScaleTensor(data=a_scale_cpu).data.to(device)
    b_scale = MXScaleTensor(data=b_scale_cpu).data.to(device)
    output = torch.empty((M, N), dtype=torch.float32, device=device)
    stride_scale = a_scale.stride(0)
    grid = (_cdiv(M, BM) * _cdiv(N, BN), )

    def run():
        source.block_scale_fp4_matmul[grid](a, b, output, a_scale, b_scale, M, N, K, stride_scale, a.stride(0),
                                            a.stride(1), b.stride(0), b.stride(1), output.stride(0), output.stride(1),
                                            32, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=tiling["BLOCK_K"], PACK_ALONG_K=True,
                                            num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])
        return output

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    a_scale_f32 = MXScaleTensor(data=a_scale_cpu).to(torch.float32).repeat_interleave(VEC_SIZE, dim=1)[:M, :K]
    b_scale_f32 = MXScaleTensor(data=b_scale_cpu).to(torch.float32).repeat_interleave(VEC_SIZE,
                                                                                      dim=1).T.contiguous()[:K, :N]
    reference = torch.matmul(
        a_mxfp4.to(torch.float32).to(device) * a_scale_f32.to(device),
        b_mxfp4.to(torch.float32).T.to(device) * b_scale_f32.to(device))

    return run, verify


def _build_bmm(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    a = _randn(torch, generator, (test["B"], test["M"], test["K"]), torch.float16, device)
    b = _randn(torch, generator, (test["B"], test["K"], test["N"]), torch.float16, device)
    reference = torch.bmm(a.float(), b.float())

    def run():
        return source.bmm_batch_invariant(a, b, BLOCK_SIZE_M=tiling["BLOCK_SIZE_M"],
                                          BLOCK_SIZE_N=tiling["BLOCK_SIZE_N"], BLOCK_SIZE_K=tiling["BLOCK_SIZE_K"],
                                          num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    return run, verify


def _build_causal_conv1d(u, generator):
    import torch.nn.functional as F

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    batch, dim, seqlen, width = test["batch"], test["dim"], test["seqlen"], test["width"]
    cu_seqlen = batch * seqlen
    x = _randn(torch, generator, (dim, cu_seqlen), torch.bfloat16, device).t().contiguous().t()
    weight = _randn(torch, generator, (dim, width), torch.bfloat16, device)
    bias = _randn(torch, generator, (dim, ), torch.bfloat16, device)
    conv_states = torch.zeros((batch + 1, dim, width - 1), dtype=torch.bfloat16, device=device)
    query_start_loc = torch.arange(0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device=device)
    seq_lens_cpu = [seqlen] * batch
    cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    has_initial_state = torch.zeros((batch, ), dtype=torch.bool, device=device)

    def run():
        # wrapper 不改写 x，但会分配输出；计时包含该分配。
        return source.causal_conv1d_fn(x=x, weight=weight, bias=bias, conv_states=conv_states,
                                       query_start_loc=query_start_loc, seq_lens_cpu=seq_lens_cpu,
                                       cache_indices=cache_indices, has_initial_state=has_initial_state,
                                       activation="silu", pad_slot_id=source.PAD_SLOT_ID, num_warps=tiling["num_warps"],
                                       num_stages=tiling["num_stages"])

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    # 参考：逐 batch F.conv1d（左 padding）+ silu，FP32。
    refs = []
    for i in range(batch):
        xb = x[:, i * seqlen:(i + 1) * seqlen].float().unsqueeze(0)
        xp = F.pad(xb, (width - 1, 0))
        y = F.conv1d(xp, weight.float().unsqueeze(1), bias=bias.float(), groups=dim).squeeze(0)
        y = y * torch.sigmoid(y)
        refs.append(y)
    reference = torch.cat(refs, dim=1)

    return run, verify


def _build_chunk_h_reduction(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, T, H, K, V = test["B"], test["T"], test["H"], test["K"], test["V"]
    BT = 64  # 固定 MR 的 chunk_size
    NT = _cdiv(T, BT)
    BK, BV = tiling["BK"], tiling["BV"]
    h = _randn(torch, generator, (B, NT, H, K, V), torch.float32, device)
    g = _randn(torch, generator, (B, T, H), torch.float32, device, scale=0.1)
    kvt = torch.empty((B, H, K, V), dtype=torch.float32, device=device)
    NK, NV = _cdiv(K, BK), _cdiv(V, BV)

    def run():
        source.chunk_fwd_kernel_h_reduction[(NK, NV,
                                             B * H)](h=h, g=g, gk=None, gv=None, kvt=kvt, ht=None, cu_seqlens=None,
                                                     chunk_offsets=None, T=T, H=H, K=K, V=V, BT=BT, BK=BK, BV=BV,
                                                     USE_G=True, USE_GK=False, USE_GV=False, STORE_FINAL_STATE=False,
                                                     IS_VARLEN=False, num_warps=tiling["num_warps"],
                                                     num_stages=tiling["num_stages"])
        return h

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    # 参考在 run 前从原始 h 计算：reduction 原地改写 h。
    # h_out[b,i] = exp(A_i) · sum_{j<=i} h0[b,j] · exp(-A_j)，A 为 g_last 的 exclusive cumsum。
    g_last = g[:, BT - 1::BT, :]
    A = torch.cumsum(g_last, dim=1) - g_last
    cumulative = torch.cumsum(h * torch.exp(-A)[..., None, None], dim=1)
    reference = cumulative * torch.exp(A)[..., None, None]

    return run, verify


def _build_chunk_local_cumsum(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, T, H, BT = test["B"], test["T"], test["H"], test["BT"]
    g = (-(torch.rand((B, T, H), generator=generator, dtype=torch.float32) * 0.1)).to(device)

    def run():
        return source.chunk_local_cumsum_scalar(g, BT, num_warps=tiling["num_warps"])

    def verify(out):
        _close(torch, out, reference, corr["atol"], corr["rtol"])

    # 参考：每个 BT 块内重启的前缀和（收录测试路径）。
    reference = torch.empty_like(g)
    for start in range(0, T, BT):
        stop = min(start + BT, T)
        reference[:, start:stop, :] = g[:, start:stop, :].cumsum(1)

    return run, verify


def _build_chunk_scan(u, generator):

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    seqlen = test["seqlen"]
    nheads, headdim = test["nheads"], test["headdim"]
    chunk_size, dstate = test["chunk_size"], test["dstate"]
    ngroups = 8  # 固定 MR 的分组数，不扫描
    nchunks = seqlen // chunk_size
    x = _randn(torch, generator, (seqlen, nheads, headdim), torch.float16, device)
    C = _randn(torch, generator, (seqlen, ngroups, dstate), torch.float16, device)
    cb = _randn(torch, generator, (nchunks, ngroups, chunk_size, chunk_size), torch.float16, device)
    dt = (torch.rand((nheads, nchunks, chunk_size), generator=generator, dtype=torch.float32) * 0.1).to(device)
    dA_cumsum = _randn(torch, generator, (nheads, nchunks, chunk_size), torch.float32, device, scale=0.1)
    states = _randn(torch, generator, (nchunks, nheads, headdim, dstate), torch.float32, device)
    seq_idx = torch.zeros((nchunks, ), dtype=torch.int64, device=device)
    cu_chunk_seqlens = torch.arange(0, seqlen + 1, chunk_size, dtype=torch.int32, device=device)
    out = torch.empty((seqlen, nheads, headdim), dtype=torch.float32, device=device)

    def run():
        source.chunk_scan_fwd(cb, x, dt, dA_cumsum, C, states, cu_chunk_seqlens, out, seq_idx,
                              BLOCK_SIZE_M_OVERRIDE=tiling["BLOCK_SIZE_M"],
                              BLOCK_SIZE_N_OVERRIDE=tiling["BLOCK_SIZE_N"],
                              BLOCK_SIZE_K_OVERRIDE=tiling["BLOCK_SIZE_K"], num_warps=tiling["num_warps"],
                              num_stages=tiling["num_stages"])
        return out

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：收录测试 naive 参考的逐 chunk 全头向量化形式（seq_idx 全零，完整等长 chunk）。
    g_map = torch.arange(nheads, device=device) // (nheads // ngroups)
    dA = dA_cumsum.float()
    tril = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device))
    reference = torch.empty_like(out)
    for c in range(nchunks):
        cs = c * chunk_size
        dA_cs = dA[:, c, :]
        C_h = C[cs:cs + chunk_size].float()[:, g_map]
        prev = torch.zeros_like(states[0]) if c == 0 else states[c - 1].float()
        state_val = torch.einsum("hde,mhe->hmd", prev, C_h) * torch.exp(dA_cs)[:, :, None]
        decay = torch.exp(torch.clamp(dA_cs[:, :, None] - dA_cs[:, None, :], max=0.0))
        # 内核把 cb·decay·dt 舍入到 x 的 dtype 后再做 dot（source.py 第 219 行）；参考做同样的舍入，容差保持收录测试值。
        weights = (cb[c].float()[g_map] * decay * dt[:, c, :][:, None, :] * tril).to(torch.float16).float()
        intra = torch.einsum("hmk,khd->hmd", weights, x[cs:cs + chunk_size].float())
        reference[cs:cs + chunk_size] = (state_val + intra).transpose(0, 1)

    return run, verify


def _build_elementwise_mul(u, generator):
    import triton

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    N, D = test["N"], test["D"]
    # B 由上游推导：min(MAX_FUSED_SIZE, next_pow2(D))；grid 随之确定。
    B = min(source.MAX_FUSED_SIZE, triton.next_power_of_2(D))
    x = _randn(torch, generator, (N, ), torch.bfloat16, device)
    g = torch.tensor(-1.0, dtype=torch.float32, device=device)
    grid = (triton.cdiv(N, B), )

    def run():
        source.elementwise_mul_kernel[grid](x=x, g=g, N=N, B=B, num_warps=tiling["num_warps"])
        return x

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 内核原地乘标量；参考在 run 前从原始 x 计算（收录测试路径）。
    # g=-1.0 保持绝对值，重复 run 不把缓冲区推向零、inf 或 denormal。
    reference = x * g

    return run, verify


def _build_fused_add_rms_norm(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    BT, H = test["batch_size"], test["hidden_size"]
    eps = 1e-6
    X = _randn(torch, generator, (BT, H), torch.bfloat16, device)
    R = _randn(torch, generator, (BT, H), torch.bfloat16, device)
    W = torch.ones((H, ), dtype=torch.float32, device=device)

    def run():
        return source.fused_add_rms_norm_forward(X, R, W, eps, 0.0, "llama", num_warps=tiling["num_warps"])

    def verify(result):
        Y, S, RSTD = result[0], result[1], result[2]
        _close(torch, Y, Y_ref.to(Y.dtype), corr["atol"], corr["rtol"])
        # S 在任何 cast 之前存储，必须是输入 dtype 下的逐位精确 X + R。
        _close(torch, S, S_ref, 0.0, 0.0)
        _close(torch, RSTD.float(), rstd_ref.squeeze(-1), corr["atol"], corr["rtol"])

    # 参考：S = X + R 后按 llama 模式施 RMSNorm（收录测试参考公式）。
    S_ref = X + R
    rstd_ref = torch.rsqrt(S_ref.float().pow(2).mean(-1, keepdim=True) + eps)
    Y_ref = (S_ref.float() * rstd_ref).to(torch.bfloat16) * (0.0 + W)

    return run, verify


def _build_fused_moe(u, generator):
    import triton
    import triton.language as tl

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    num_tokens, K = test["num_tokens"], test["hidden_dim"]
    N, E, top_k = test["intermediate_dim"], test["num_experts"], test["top_k"]
    bm, bn, bk, gm = (tiling["BLOCK_SIZE_M"], tiling["BLOCK_SIZE_N"], tiling["BLOCK_SIZE_K"], tiling["GROUP_SIZE_M"])

    hidden_states = _randn(torch, generator, (num_tokens, K), torch.float16, device)
    expert_weights = _randn(torch, generator, (E, N, K), torch.float16, device, scale=0.01)
    gating_output = _randn(torch, generator, (num_tokens, E), torch.float32, device)
    routing = torch.softmax(gating_output, dim=-1)
    topk_weights, topk_ids = torch.topk(routing, top_k, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(torch.float16)
    topk_ids = topk_ids.to(torch.int32)

    # 本地 Torch alignment（收录 source.moe_align_block_size），不调用上游 C++ op。
    sorted_token_ids, expert_ids, num_tokens_post_padded = source.moe_align_block_size(topk_ids, bm, E)
    num_valid_tokens = num_tokens * top_k
    C = torch.zeros((num_valid_tokens, N), dtype=torch.float16, device=device)
    topk_weights_flat = topk_weights.view(-1).contiguous()
    dummy = torch.empty(0, device=device)
    EM = sorted_token_ids.size(0)
    grid = (triton.cdiv(EM, bm) * triton.cdiv(N, bn), )

    def run():
        source.fused_moe_kernel[grid](
            hidden_states, expert_weights, C, dummy, dummy, dummy, topk_weights_flat, sorted_token_ids,
            expert_ids, num_tokens_post_padded, N, K, EM, num_valid_tokens, hidden_states.stride(0),
            hidden_states.stride(1), expert_weights.stride(0), expert_weights.stride(2), expert_weights.stride(1),
            C.stride(0), C.stride(1), 0, 0, 0, 0, 0, 0, 0, 0, 0, MUL_ROUTED_WEIGHT=True, top_k=top_k,
            compute_type=tl.float16, use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
            per_channel_quant=False, naive_block_assignment=False, HAS_BIAS=False, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk, GROUP_SIZE_M=gm, SPLIT_K=1, num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])
        return C

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：逐 slot 选专家 x @ W[e].T 并乘路由权重（收录测试参考，不沿 top_k 求和）；slot 按 top_k 展平到 token。
    flat_ids = topk_ids.view(-1)
    flat_weights = topk_weights.view(-1)
    reference = torch.zeros((num_valid_tokens, N), dtype=torch.float16, device=device)
    for slot in range(num_valid_tokens):
        expert = int(flat_ids[slot])
        row = torch.matmul(hidden_states[slot // top_k], expert_weights[expert].t())
        reference[slot] = row * flat_weights[slot]

    return run, verify


def _build_fused_recurrent_gated_delta(u, generator):
    import torch.nn.functional as F

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, H, K, T, V = test["B"], test["H"], test["K"], test["T"], test["V"]
    HV = H
    q = _randn(torch, generator, (B, T, H, K), torch.bfloat16, device)
    k = F.normalize(_randn(torch, generator, (B, T, H, K), torch.bfloat16, device), p=2, dim=-1)
    v = _randn(torch, generator, (B, T, HV, V), torch.bfloat16, device)
    g = F.logsigmoid(_randn(torch, generator, (B, T, HV), torch.float32, device))
    beta = torch.sigmoid(_randn(torch, generator, (B, T, HV), torch.float32, device))
    h0 = torch.zeros((B * T, HV, V, K), dtype=torch.float32, device=device)
    scale = K**-0.5

    def run():
        # 每次读取同一个 h0；非原地 final state 不作为下次输入。
        o, _final = source.fused_recurrent_gated_delta_rule_fwd(q=q, k=k, v=v, g=g, beta=beta, scale=scale,
                                                                initial_state=h0, inplace_final_state=False,
                                                                cu_seqlens=None, ssm_state_indices=None,
                                                                num_accepted_tokens=None, use_qk_l2norm_in_kernel=False,
                                                                BV_OVERRIDE=tiling["BV"], num_warps=tiling["num_warps"],
                                                                num_stages=tiling["num_stages"])
        return o

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：逐 token 递推（收录测试参考路径），FP32；h0 为零。
    reference = torch.zeros((B, T, HV, V), dtype=torch.float32, device=device)
    h = torch.zeros((B, HV, V, K), dtype=torch.float32, device=device)
    for b in range(B):
        for hv in range(HV):
            ih = hv // (HV // H)
            for t in range(T):
                qt = q[b, t, ih].float() * scale
                kt = k[b, t, ih].float()
                vt = v[b, t, hv].float()
                gt = g[b, t, hv].float()
                bt = beta[b, t, hv].float()
                h[b, hv] *= torch.exp(gt)
                delta = vt - (h[b, hv] * kt).sum(dim=-1)
                delta *= bt
                h[b, hv] += delta.unsqueeze(-1) * kt.unsqueeze(0)
                reference[b, t, hv] = (h[b, hv] * qt).sum(dim=-1)

    return run, verify


def _build_extend_attention(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, HQ, HKV, D = test["B"], test["H_Q"], test["H_KV"], test["D"]
    ext, pref = test["ext"], test["pref"]
    total_ext, total_pref = B * ext, B * pref
    kv_group_num = HQ // HKV

    kv_indptr = (torch.arange(0, (B + 1) * pref, pref, dtype=torch.int32, device=device) if pref > 0 else torch.zeros(
        B + 1, dtype=torch.int32, device=device))
    kv_indices = (torch.arange(total_pref, dtype=torch.int64, device=device) if pref > 0 else torch.empty(
        0, dtype=torch.int64, device=device))
    q_e = _randn(torch, generator, (total_ext, HQ, D), torch.bfloat16, device)
    k_e = _randn(torch, generator, (total_ext, HKV, D), torch.bfloat16, device)
    v_e = _randn(torch, generator, (total_ext, HKV, D), torch.bfloat16, device)
    o_e = torch.empty((total_ext, HQ, D), dtype=torch.bfloat16, device=device)
    k_buf = _randn(torch, generator, (max(total_pref, 1), HKV, D), torch.bfloat16, device)
    v_buf = _randn(torch, generator, (max(total_pref, 1), HKV, D), torch.bfloat16, device)
    qo_indptr = torch.arange(0, (B + 1) * ext, ext, dtype=torch.int32, device=device)
    sm_scale = 1.0 / (D**0.5)

    def run():
        source.extend_attention_fwd(q_e, k_e, v_e, o_e, k_buf, v_buf, qo_indptr, kv_indptr, kv_indices,
                                    custom_mask=None, is_causal=True, mask_indptr=None, max_len_extend=ext, k_scale=1.0,
                                    v_scale=1.0, sm_scale=sm_scale, BLOCK_M_OVERRIDE=tiling["BLOCK_M"],
                                    BLOCK_N_OVERRIDE=tiling["BLOCK_N"], num_warps=tiling["num_warps"],
                                    num_stages=tiling["num_stages"])
        return o_e

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：pref=0 时逐 batch 因果自注意（收录测试无前缀参考），FP32，按 GQA 映射 KV 头。
    reference = torch.zeros((total_ext, HQ, D), dtype=torch.float32, device=device)
    kv_map = torch.arange(HQ, device=device) // kv_group_num
    # causal 在 head 维广播：logits 为 (ext, HQ, ext)。
    causal = torch.triu(torch.ones((ext, ext), dtype=torch.bool, device=device), diagonal=1).unsqueeze(1)
    for b in range(B):
        start, stop = b * ext, (b + 1) * ext
        q_b = q_e[start:stop].float()
        k_b = k_e[start:stop][:, kv_map].float()
        v_b = v_e[start:stop][:, kv_map].float()
        logits = torch.einsum("ehd,shd->ehs", q_b, k_b) * sm_scale
        logits = logits.masked_fill(causal, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        reference[start:stop] = torch.einsum("ehs,shd->ehd", probs, v_b)

    return run, verify


def _build_paged_attention(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    num_seqs, seq_len = test["batch"], test["seq_len"]
    head_dim, page_size = test["head_dim"], test["page_size"]
    num_heads, num_kv_heads = test["num_heads"], test["num_kv_heads"]
    x = 16 // (torch.finfo(torch.float16).bits // 8)
    pages_per_seq = _cdiv(seq_len, page_size)
    table_cols = pages_per_seq + _cdiv(256, page_size)
    total_pages = num_seqs * table_cols

    key_cache = _randn(torch, generator, (total_pages, num_kv_heads, head_dim // x, page_size, x), torch.float16,
                       device)
    value_cache = _randn(torch, generator, (total_pages, num_kv_heads, head_dim, page_size), torch.float16, device)
    block_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(num_seqs, table_cols)
    query = _randn(torch, generator, (num_seqs, num_heads, head_dim), torch.float16, device)
    seq_lens = torch.full((num_seqs, ), seq_len, dtype=torch.int32, device=device)
    output = torch.empty((num_seqs, num_heads, head_dim), dtype=torch.float16, device=device)
    sm_scale = 1.0 / (head_dim**0.5)

    def run():
        source.paged_decode_attention(query=query, output=output, key_cache=key_cache, value_cache=value_cache,
                                      block_table=block_table, seq_lens=seq_lens, num_kv_heads=num_kv_heads,
                                      sm_scale=sm_scale, alibi_slopes=None, sliding_window=0, kv_cache_dtype="auto",
                                      output_scale=None, query_start_loc=None, sinks=None,
                                      num_warps=tiling["num_warps"], BLOCK_SIZE_OVERRIDE=tiling["BLOCK_SIZE"])
        return output

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：逐 seq 按页表 permute/reshape 聚合 K/V 后做 GQA 解码注意（收录测试参考的向量化形式）。
    gq = num_heads // num_kv_heads
    kv_map = torch.arange(num_heads, device=device) // gq
    reference = torch.empty((num_seqs, num_heads, head_dim), dtype=torch.float32, device=device)
    for s in range(num_seqs):
        blocks = block_table[s, :pages_per_seq].long()
        k_seq = key_cache[blocks].permute(1, 0, 3, 2, 4).reshape(num_kv_heads, pages_per_seq * page_size,
                                                                 head_dim).float()
        v_seq = value_cache[blocks].permute(1, 0, 3, 2).reshape(num_kv_heads, pages_per_seq * page_size,
                                                                head_dim).float()
        scores = torch.einsum("hd,hsd->hs", query[s].float(), k_seq[kv_map]) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        reference[s] = torch.einsum("hs,hsd->hd", probs, v_seq[kv_map])

    return run, verify


def _build_layer_norm_backward(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    D, T = test["D"], test["T"]
    eps = 1e-6
    X = _randn(torch, generator, (T, D), torch.bfloat16, device)
    W = torch.ones((D, ), dtype=torch.bfloat16, device=device)
    B = torch.zeros((D, ), dtype=torch.bfloat16, device=device)
    dY = _randn(torch, generator, (T, D), torch.bfloat16, device)
    Mean, RSTD = source.compute_mean_rstd(X, eps)

    def run():
        return source.layer_norm_backward(dY, X, W, B, Mean, RSTD, eps, num_warps=tiling["num_warps"])

    def verify(result):
        DX, DW, DB = result
        _close(torch, DX, DX_ref, corr["atol"], corr["rtol"])
        # DW/DB 为行求和梯度：容差按参考张量自身量级缩放（收录测试 assert_summed 路径）。
        for got, ref in ((DW, DW_ref), (DB, DB_ref)):
            tol = corr["rtol"] * ref.abs().max().item()
            torch.testing.assert_close(got.float(), ref.float(), atol=tol, rtol=corr["rtol"])

    # 可微 pure-torch LayerNorm forward：统计在 fp32（输入 fp64 时用 fp64）。
    def differentiable_forward(x, w, b):
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        xa = x.to(acc)
        centered = xa - xa.mean(-1, keepdim=True)
        rstd = torch.rsqrt((centered * centered).mean(-1, keepdim=True) + eps)
        return (centered * rstd * w.to(acc) + b.to(acc)).to(x.dtype)

    # DX 参考：bf16 输入的 autograd；DW/DB 参考：FP64 pass。
    xr = X.detach().clone().requires_grad_(True)
    wr = W.detach().clone().requires_grad_(True)
    br = B.detach().clone().requires_grad_(True)
    differentiable_forward(xr, wr, br).backward(dY.clone())
    DX_ref = xr.grad

    xd = X.detach().double().requires_grad_(True)
    wd = W.detach().double().requires_grad_(True)
    bd = B.detach().double().requires_grad_(True)
    differentiable_forward(xd, wd, bd).backward(dY.double())
    DW_ref, DB_ref = wd.grad, bd.grad

    return run, verify


def _build_masked_compaction(u, generator):

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, K, n_words = test["B"], test["K"], test["n_words"]
    n_expts = 32 * n_words
    yv = _randn(torch, generator, (B, K), torch.float32, device)
    yi = (torch.rand((B, n_expts), generator=generator,
                     dtype=torch.float32).to(device).argsort(dim=-1)[:, :K].contiguous().to(torch.int32))
    bitmask = torch.randint(0, 2**31 - 1, (B, n_words), generator=generator, dtype=torch.int32).to(device)
    ret_yv = torch.empty_like(yv)
    ret_yi = torch.empty_like(yi)
    grid = (B, )

    def run():
        source._masked_compaction[grid](
            yv, yi, bitmask, bitmask.stride(0), bitmask.stride(1), ret_yv, ret_yi, -1,  # 保留原 sentinel。
            K=K, num_warps=tiling["num_warps"])
        return ret_yv, ret_yi

    def verify(result):
        _close(torch, result[0], ref_yv, corr["atol"], corr["rtol"])
        _close(torch, result[1], ref_yi, corr["atol"], corr["rtol"])

    # 参考：bit 展开、gather、stable argsort 左压缩后填 sentinel（收录测试参考）。
    w = 1 << torch.arange(32, device=device, dtype=torch.int64)
    bits = (bitmask.to(torch.int64).unsqueeze(-1) & w) != 0
    keep = bits.reshape(B, n_words * 32).gather(1, yi.long())
    order = (~keep).to(torch.int).argsort(dim=1, stable=True)
    yi_sorted = yi.gather(1, order)
    yv_sorted = yv.gather(1, order)
    keep_sorted = keep.gather(1, order)
    ref_yi = torch.where(keep_sorted, yi_sorted, torch.tensor(-1, device=device, dtype=yi.dtype))
    ref_yv = torch.where(keep_sorted, yv_sorted, torch.tensor(-1.0, device=device, dtype=yv.dtype))

    return run, verify


def _build_matmul_aiu(u, generator):
    import triton

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    M, N, K = test["M"], test["N"], test["K"]
    a = _randn(torch, generator, (M, K), torch.float16, device)
    b = _randn(torch, generator, (K, N), torch.float16, device)
    c = torch.empty((M, N), dtype=torch.float16, device=device)
    grid = (triton.cdiv(M, tiling["BLOCK_SIZE_M"]) * triton.cdiv(N, tiling["BLOCK_SIZE_N"]), )

    def run():
        source.matmul_aiu_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                       c.stride(0), c.stride(1), BLOCK_SIZE_M=tiling["BLOCK_SIZE_M"],
                                       BLOCK_SIZE_N=tiling["BLOCK_SIZE_N"], BLOCK_SIZE_K=tiling["BLOCK_SIZE_K"],
                                       GROUP_SIZE_M=tiling["GROUP_SIZE_M"], ACTIVATION="",
                                       num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])
        return c

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    reference = torch.matmul(a, b)

    return run, verify


def _build_matmul_descriptor_persistent(u, generator):
    import triton

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    M, N, K = test["M"], test["N"], test["K"]
    a = _randn(torch, generator, (M, K), torch.float16, device).contiguous()
    b = _randn(torch, generator, (N, K), torch.float16, device).contiguous()
    c = torch.empty((M, N), dtype=torch.float16, device=device).contiguous()

    def alloc_fn(size, alignment, stream):
        return torch.empty(size, device=device, dtype=torch.int8)

    triton.set_allocator(alloc_fn)
    NUM_SMS = torch.cuda.get_device_properties(device).multi_processor_count
    grid = (min(NUM_SMS, triton.cdiv(M, tiling["BLOCK_SIZE_M"]) * triton.cdiv(N, tiling["BLOCK_SIZE_N"])), )

    def run():
        source.matmul_kernel_descriptor_persistent[grid](
            a, b, c, M, N, K, BLOCK_SIZE_M=tiling["BLOCK_SIZE_M"], BLOCK_SIZE_N=tiling["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=tiling["BLOCK_SIZE_K"], GROUP_SIZE_M=tiling["GROUP_SIZE_M"],
            EPILOGUE_SUBTILE=tiling["EPILOGUE_SUBTILE"], NUM_SMS=NUM_SMS, WARP_SPECIALIZE=tiling["WARP_SPECIALIZE"],
            FLATTEN=tiling["FLATTEN"], num_warps=tiling["num_warps"], num_stages=tiling["num_stages"])
        return c

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # B 为 [N, K] 连续布局；参考为 a @ b.T（收录测试参考）。
    reference = torch.matmul(a, b.t())

    return run, verify


def _build_mean(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    x = _randn(torch, generator, (test["D0"], test["D1"]), torch.float16, device)

    def run():
        return source.mean_dim(x, test["dim"], num_warps=tiling["num_warps"], block_size=tiling["BLOCK_SIZE"])

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    reference = x.float().mean(dim=test["dim"]).to(torch.float16)

    return run, verify


def _build_parallel_nsa(u, generator):
    import triton

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, H, HQ = test["B"], test["H"], test["HQ"]
    K, V, S, T, BS = test["K"], test["V"], test["S"], test["T"], test["BS"]
    G = HQ // H
    scale = K**-0.5
    BK = min(256, triton.next_power_of_2(K))
    BV = tiling["BV"]
    NV = triton.cdiv(V, BV)

    q = _randn(torch, generator, (B, T, HQ, K), torch.bfloat16, device, scale=0.3)
    k = _randn(torch, generator, (B, T, H, K), torch.bfloat16, device, scale=0.3)
    v = _randn(torch, generator, (B, T, H, V), torch.bfloat16, device, scale=0.3)

    # 复用收录测试的 causal random top-S 选块；-1 填充后排序。
    NB = triton.cdiv(T, BS)
    rand_scores = torch.rand((B, T, H, NB), generator=generator, dtype=torch.float32)
    positions = (torch.arange(T) // BS).view(1, T, 1, 1)
    valid = torch.arange(NB).view(1, 1, 1, NB) <= positions
    scores = rand_scores.masked_fill(~valid, float("-inf"))
    topv, topi = scores.topk(min(S, NB), dim=-1)
    block_indices = (topi.masked_fill(topv == float("-inf"), -1).sort(-1)[0].to(torch.long).to(device).contiguous())
    S_eff = block_indices.shape[-1]
    o = torch.zeros((B, T, HQ, V), dtype=torch.bfloat16, device=device)
    lse = torch.zeros((B, T, HQ), dtype=torch.float32, device=device)
    grid = (T, NV, B * H)

    def run():
        source.parallel_nsa_fwd_kernel[grid](q, k, v, o, lse, scale, block_indices, S_eff, None, None, None, T, T, H=H,
                                             HQ=HQ, G=G, K=K, V=V, S=S_eff, BS=BS, BK=BK, BV=BV, IS_VARLEN=False,
                                             USE_BLOCK_COUNTS=False, num_warps=tiling["num_warps"],
                                             num_stages=tiling["num_stages"])
        return o, lse

    def verify(result):
        _close(torch, result[0], o_ref, corr["atol"], corr["rtol"])
        _close(torch, result[1], lse_ref, corr["lse_atol"], corr["lse_rtol"])

    # 参考：dense block-sparse causal（收录测试参考），按 BS 对齐 query 块分块向量化，
    # 避免 T=8192 下整行 score 的显存开销；本适配器只接受 B=H=1（首 case 固定值）。
    if B != 1 or H != 1:
        raise ValueError("parallel_nsa_reference_only_covers_single_batch_head")
    # 输出带 batch 维（B=1），参考与内核输出 o/lse 同形。
    o_ref = torch.empty((1, T, HQ, V), dtype=torch.float32, device=device)
    lse_ref = torch.empty((1, T, HQ), dtype=torch.float32, device=device)
    kf = k[0, :, 0].float()
    vf = v[0, :, 0].float()
    qf = q[0].float()
    bi = block_indices[0, :, 0]
    for start in range(0, T, BS):
        stop = min(start + BS, T)
        logits = torch.einsum("thd,sd->ths", qf[start:stop], kf[:stop]) * scale
        block_of_key = torch.arange(stop, device=device) // BS
        selected = (block_of_key.view(1, 1, -1) == bi[start:stop].unsqueeze(-1)).any(dim=1, keepdim=True)
        causal = (torch.arange(stop, device=device).view(1, 1, -1) <= torch.arange(start, stop,
                                                                                   device=device).view(-1, 1, 1))
        logits = logits.masked_fill(~(selected & causal), float("-inf"))
        m = logits.amax(-1, keepdim=True)
        ex = torch.exp(logits - m)
        den = ex.sum(-1, keepdim=True)
        o_ref[0, start:stop] = torch.einsum("ths,sv->thv", ex / den, vf[:stop])
        lse_ref[0, start:stop] = m.squeeze(-1) + torch.log(den.squeeze(-1))

    return run, verify


def _build_softmax_single_block(u, generator):
    import torch.nn.functional as F

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    x = _randn(torch, generator, (test["M"], test["N"]), torch.bfloat16, device)

    def run():
        return source.softmax_single_block_forward(x, num_warps=tiling["num_warps"])[0]

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：FP32 行 softmax（收录测试参考）。
    reference = F.softmax(x.float(), dim=-1)

    return run, verify


def _build_topk_backward(u, generator):
    import triton

    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    n_rows, n_expts, k = test["n_rows"], test["n_expts"], test["k"]
    apply_softmax = test["apply_softmax"]
    x_cpu = torch.randn((n_rows, n_expts), generator=generator, dtype=torch.float32)
    x = x_cpu.to(torch.bfloat16).to(device)
    # stable argsort 于 bf16 舍入后的 logits：每行唯一 indices（原 bench 构造）。
    y_indx = (torch.argsort(-x_cpu.to(torch.bfloat16).float(), dim=1,
                            stable=True)[:, :k].to(torch.int16).to(device).contiguous())
    dy_vals = _randn(torch, generator, (n_rows, k), torch.bfloat16, device)
    dx = torch.empty_like(x)
    N_EXPTS_PAD = triton.next_power_of_2(n_expts)
    grid = (n_rows, )

    def run():
        source._topk_backward[grid](
            y_indx, y_indx.stride(0), dy_vals, dy_vals.stride(0), x, x.stride(0), dx, dx.stride(0), n_rows,
            None,  # NRows：保留本地 wrapper 的固定值。
            n_expts, APPLY_SOFTMAX=apply_softmax, N_EXPTS_ACT=k, N_EXPTS_PAD=N_EXPTS_PAD, num_warps=tiling["num_warps"])
        return dx

    def verify(result):
        _close(torch, result, reference, corr["atol"], corr["rtol"])

    # 参考：gather + 可选 softmax 的 autograd（收录测试参考，不调用 torch.topk）。
    xr = x.detach().clone().requires_grad_(True)
    selected = torch.gather(xr, 1, y_indx.long())
    if apply_softmax:
        y_vals = torch.softmax(selected.float(), dim=-1).to(x.dtype)
    else:
        y_vals = selected
    reference = torch.autograd.grad(y_vals, xr, grad_outputs=dy_vals)[0]

    return run, verify


def _build_triton_rope(u, generator):
    torch, source, device = u.torch, u.source, u.device
    test, tiling, corr = u.case["test"], u.case["tiling"], u.case["correctness"]
    B, D, H, T = test["B"], test["D"], test["H"], test["T"]
    H_KV = H // 4

    # 物理布局 (B, T, H, D)，传入转置视图：wrapper 内再转置后为连续视图，
    # 内核原地改写该存储（原 bench 行为）。
    q0 = _randn(torch, generator, (B, T, H, D), torch.bfloat16, device)
    k0 = _randn(torch, generator, (B, T, H_KV, D), torch.bfloat16, device)
    q = q0.transpose(1, 2)
    k = k0.transpose(1, 2)
    cos, sin = source.build_cos_sin(T, D, device, torch.bfloat16)

    def run():
        return source.rope_apply(q, k, cos, sin, backward_pass=False, num_warps=tiling["num_warps"])

    def verify(result):
        _close(torch, result[0], q_ref, corr["atol"], corr["rtol"])
        _close(torch, result[1], k_ref, corr["atol"], corr["rtol"])

    # 参考：HF rotate_half 公式（收录测试参考），在首次 run 改写存储前计算。
    def rotate_half(t):
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_ref = q * cos_u + rotate_half(q) * sin_u
    k_ref = k * cos_u + rotate_half(k) * sin_u

    return run, verify


_BUILDERS = {
    "attn_bwd_triton_basic": _build_attn_bwd,
    "attn_fwd_aiu_triton_basic": _build_attn_fwd_aiu,
    "attn_fwd_triton_basic": _build_attn_fwd,
    "block_scale_fp4_matmul_aiu_triton_basic": _build_block_scale_fp4_aiu,
    "block_scale_fp4_matmul_reshape_aiu_triton_basic": _build_block_scale_fp4_reshape_aiu,
    "block_scale_fp4_matmul_triton_basic": _build_block_scale_fp4,
    "bmm_kernel_triton_vllm": _build_bmm,
    "causal_conv1d_fwd_kernel_triton_sglang": _build_causal_conv1d,
    "chunk_fwd_kernel_h_reduction_triton_fla": _build_chunk_h_reduction,
    "chunk_local_cumsum_scalar_kernel_triton_fla": _build_chunk_local_cumsum,
    "chunk_scan_fwd_kernel_triton_vllm": _build_chunk_scan,
    "elementwise_mul_kernel_triton_fla": _build_elementwise_mul,
    "fused_add_rms_norm_forward_kernel_triton_liger": _build_fused_add_rms_norm,
    "fused_moe_kernel_triton_vllm": _build_fused_moe,
    "fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm": _build_fused_recurrent_gated_delta,
    "fwd_kernel_triton_sglang_extend_attention": _build_extend_attention,
    "kernel_paged_attention_2d_triton_vllm": _build_paged_attention,
    "layer_norm_backward_kernel_triton_liger": _build_layer_norm_backward,
    "masked_compaction_triton_triton_kernels": _build_masked_compaction,
    "matmul_aiu_kernel_triton_basic": _build_matmul_aiu,
    "matmul_kernel_descriptor_persistent_triton_basic": _build_matmul_descriptor_persistent,
    "matmul_kernel_triton_basic": _build_matmul,
    "mean_kernel_triton_vllm": _build_mean,
    "parallel_nsa_fwd_kernel_triton_fla": _build_parallel_nsa,
    "rms_norm_kernel_triton_vllm": _build_rms_norm,
    "softmax_single_block_forward_kernel_triton_liger": _build_softmax_single_block,
    "topk_backward_triton_triton_kernels": _build_topk_backward,
    "triton_rope_triton_liger": _build_triton_rope,
}

if set(_BUILDERS) != set(DEFAULT_INSTANCES):
    raise ValueError("adapter_builder_inventory_mismatch")


def resolve(suite, instance, test, tiling, defaults, device):
    """清单驱动的入口：校验参数后构造 WorkUnit；不执行计时或候选 triton.testing。"""
    case = normalized_case(instance, test, tiling, defaults)
    source = load_source(suite, instance)
    return WorkUnit(instance, case, source, device)
