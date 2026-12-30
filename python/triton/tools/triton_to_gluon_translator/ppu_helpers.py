# type: ignore

from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

from triton.experimental.gluon.language.ppu.ppu0010 import mma_v1
from triton.experimental.gluon.language.ppu.ppu0015 import mma_v2, mma_scaled as mma_scaled_v2
from triton.experimental.gluon.language.ppu.ppu0017 import (
    mma_v3,
    mma_scaled as mma_scaled_v3,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
    fence_async_shared,
    aiu,
    mbarrier,
)
from triton.language.target_info import current_target
from triton._utils import is_ppu_device

from triton.tools.triton_to_gluon_translator.common_helpers import *  # noqa: F401,F403
from triton.tools.triton_to_gluon_translator.common_helpers import (
    default_blocked_layout,
    get_num_threads_per_warp,
    tl_dot_decomposed_block_scales_impl,
)
from triton.tools.triton_to_gluon_translator.hopper_helpers import (
    _get_default_input_precision,
    _get_default_max_num_imprecise_acc,
)

# ---- architecture detection ----

_IS_PPU_DEVICE: ttgl.constexpr = is_ppu_device()


@gluon.constexpr_function
def _is_ppu0010(target=None):
    return _IS_PPU_DEVICE and target is not None and str(target.arch) == "80"


@gluon.constexpr_function
def _is_ppu0015(target=None):
    return _IS_PPU_DEVICE and target is not None and str(target.arch) == "89"


@gluon.constexpr_function
def _is_ppu0017(target=None):
    return _IS_PPU_DEVICE and target is not None and str(target.arch) == "90"


# ---- PPU MMA layouts ----


@gluon.constexpr_function
def get_mma_layout(shape, num_warps, version):
    rank = len(shape)
    assert rank in [2, 3], "PPU MMA supports 2D or batched 3D shapes"
    if rank == 2:
        return ttgl.ppu.PPUMMADistributedLayout(version=[version, 0], warps_per_cta=[num_warps, 1],
                                                instr_shape=[16, 16])
    return ttgl.ppu.PPUMMADistributedLayout(version=[version, 0], warps_per_cta=[num_warps, 1, 1],
                                            instr_shape=[1, 16, 16])


@gluon.constexpr_function
def get_mma_k_width(a_ty, b_ty):
    min_bitwidth = min(a_ty.element_ty.primitive_bitwidth, b_ty.element_ty.primitive_bitwidth)
    return max(32 // min_bitwidth, 1)


@gluon.constexpr_function
def get_wgmma_layout(num_warps, c_shape, a_dtype):
    k = 256 // a_dtype.primitive_bitwidth
    assert c_shape[0] % 64 == 0 and c_shape[1] % 16 == 0, "c_shape must be divisible by [64, 16]"

    # fmt: off
    if a_dtype.is_floating():
        valid_n = [256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176,
                   168, 160, 152, 144, 136, 128, 120, 112, 104, 96,  88,  # noqa: E241
                    80,  72,  64,  56,  48,  40,  32,  24,  16,  8]       # noqa: E241, E127
    else:
        assert a_dtype.is_int()
        valid_n = [224, 208, 192, 176, 160, 144, 128, 112, 96, 80, 64, 48, 32, 24, 16, 8]
    # fmt: on

    m = 16
    m_warps = max(c_shape[0] // m, 1)
    n_warps = max(num_warps // m_warps, 1)
    max_n = max(c_shape[1] // n_warps, 8)
    instr_shape = None
    for n in valid_n:
        if c_shape[1] % n == 0 and n <= max_n:
            instr_shape = [m, n, k]
            break
    assert instr_shape is not None, "Failed to find valid WGMMA instruction shape"

    warps_per_tile = [4, 1]
    shape_per_warp = [16, instr_shape[1]]
    while True:
        if warps_per_tile[0] * warps_per_tile[1] >= num_warps:
            break
        if c_shape[0] > shape_per_warp[0] * warps_per_tile[0]:
            warps_per_tile[0] *= 2
        else:
            warps_per_tile[1] *= 2

    return ttgl.ppu.PPUMMADistributedLayout(version=[4, 0], warps_per_cta=warps_per_tile, instr_shape=instr_shape)


# ---- PPU MMA dot (ppu0010/ppu0015/ppu0017) ----


@gluon.jit
def tl_dot_mma(a, b, acc, input_precision, out_dtype, version: ttgl.constexpr, mma_fn: ttgl.constexpr):
    mma_layout: ttgl.constexpr = get_mma_layout(a.type.shape, ttgl.num_warps(), version)
    k_width: ttgl.constexpr = get_mma_k_width(a.type, b.type)
    a_layout: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=k_width)
    b_layout: ttgl.constexpr = ttgl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=k_width)

    a = ttgl.convert_layout(a, a_layout)
    b = ttgl.convert_layout(b, b_layout)

    if acc is not None:
        accumulator = ttgl.convert_layout(acc, mma_layout)
    else:
        accumulator = ttgl.zeros(a.shape[:-1] + [b.shape[-1]], out_dtype, layout=mma_layout)

    result = mma_fn(a, b, accumulator, input_precision)

    if acc is not None:
        layout: ttgl.constexpr = acc.type.layout
    else:
        layout: ttgl.constexpr = default_blocked_layout(result.type.shape, ttgl.num_warps())
    return ttgl.convert_layout(result, layout)


# ---- PPU WGMMA dot (ppu0017 only) ----

_WGMMA_USE_ASYNC = ttgl.constexpr(False)


@gluon.constexpr_function
def _operand_supports_ppu_mma(dtype: ttgl.dtype) -> bool:
    return (dtype.is_fp8() or dtype.is_fp16() or dtype.is_bf16() or dtype.is_fp32() or dtype.is_fp64()
            or dtype.is_int8() or dtype.is_uint8())


@gluon.constexpr_function
def tl_dot_wgmma_supported(a_ty, b_ty, num_warps, input_precision, max_num_imprecise_acc, out_dtype) -> bool:
    M = a_ty.shape[0]
    N = b_ty.shape[1]
    K = a_ty.shape[-1]

    a_dtype = a_ty.element_ty
    b_dtype = b_ty.element_ty

    # Integer WGMMA is not supported on PPU0017.
    if a_dtype.is_int() or b_dtype.is_int():
        return False

    # If k size is smaller than the native mma size, we cannot use MMA.
    if K < 256 // a_dtype.primitive_bitwidth:
        return False

    # Only rank 2 supported.
    if len(a_ty.shape) != 2 or len(b_ty.shape) != 2:
        return False

    # Minimum 4 warps.
    if num_warps % 4 != 0:
        return False

    # Minimum MMA instruction shape along M and N.
    if M % 64 != 0 or N % 16 != 0:
        return False

    # Accepted LHS dtypes
    if a_dtype not in [ttgl.float8e5, ttgl.float8e4nv, ttgl.float16, ttgl.bfloat16, ttgl.float32]:
        return False

    # Check float8 -> float32 accumulation with imprecise acc.
    if max_num_imprecise_acc < 32 and a_dtype in [ttgl.float8e5, ttgl.float8e4nv] and out_dtype.is_fp32():
        return False

    # fp32 operands require tf32.
    if a_dtype.is_fp32() and b_dtype.is_fp32():
        return input_precision == "tf32"

    # Check supported operand dtypes (supportPPUMMA(a) && supportPPUMMA(b)).
    return _operand_supports_ppu_mma(a_dtype) and _operand_supports_ppu_mma(b_dtype)


@gluon.constexpr_function
def get_shared_memory_mma_layout(type, operand_index, allow_transpose, is_fp4_padded=False, force_transpose=False):
    if not allow_transpose:
        if operand_index == 1:
            transposed = True
        else:
            transposed = False
        if force_transpose:
            transposed = not transposed
    else:
        transposed = operand_index == 1

    shape = type.shape
    swizzle_byte_width = 0
    ele_bit_width = type.element_ty.primitive_bitwidth
    packing_factor = 2 if is_fp4_padded else 1

    contig_dim_size_in_byte = ((shape[0] if transposed else shape[1]) * packing_factor * ele_bit_width // 8)
    if contig_dim_size_in_byte >= 128 and contig_dim_size_in_byte % 128 == 0:
        swizzle_byte_width = 128
    elif contig_dim_size_in_byte >= 64 and contig_dim_size_in_byte % 64 == 0:
        swizzle_byte_width = 64
    elif contig_dim_size_in_byte >= 32 and contig_dim_size_in_byte % 32 == 0:
        swizzle_byte_width = 32
    else:
        swizzle_byte_width = 0

    flatten_outer_dim = 1
    for dim in shape:
        flatten_outer_dim *= dim
    if len(shape) < 2 or flatten_outer_dim < 8:
        swizzle_byte_width = 0
    return ttgl.NVMMASharedLayout(
        swizzle_byte_width=swizzle_byte_width,
        transposed=transposed,
        element_bitwidth=ele_bit_width,
        rank=len(shape),
        fp4_padded=is_fp4_padded,
    )


@gluon.jit
def get_shared_memory_mma_operand(value, operand_index, allow_transpose, is_fp4_padded=False, force_transpose=False):
    layout: ttgl.constexpr = get_shared_memory_mma_layout(value.type, operand_index, allow_transpose, is_fp4_padded,
                                                          force_transpose)
    return ttgl.allocate_shared_memory(value.dtype, value.shape, layout, value)


@gluon.jit
def tl_dot_wgmma(a, b, acc, input_precision, max_num_imprecise_acc, out_dtype):
    el_ty: ttgl.constexpr = a.type.element_ty
    allow_transpose: ttgl.constexpr = el_ty.is_fp16() or el_ty.is_bf16()
    a_smem = get_shared_memory_mma_operand(a, 0, allow_transpose, is_fp4_padded=False, force_transpose=False)
    b_smem = get_shared_memory_mma_operand(b, 1, allow_transpose, is_fp4_padded=False, force_transpose=False)

    c_shape: ttgl.constexpr = a.shape[:-1] + [b.shape[-1]]
    if acc is not None:
        ttgl.static_assert(acc.shape == c_shape, "accumulator shape is incompatible")
        ttgl.static_assert(acc.type.element_ty == out_dtype, "accumulator dtype is incompatible")

    wgmma_layout: ttgl.constexpr = get_wgmma_layout(ttgl.num_warps(), c_shape, a.type.element_ty)

    if acc is None:
        ret_layout: ttgl.constexpr = default_blocked_layout(c_shape, ttgl.num_warps())
        acc = ttgl.zeros(c_shape, out_dtype, layout=wgmma_layout)
    else:
        ret_layout: ttgl.constexpr = acc.type.layout
        acc = ttgl.convert_layout(acc, wgmma_layout)

    fence_async_shared()
    if _WGMMA_USE_ASYNC:
        wgmma_acc = warpgroup_mma_init(acc)
        wgmma_acc = warpgroup_mma(a_smem, b_smem, wgmma_acc, is_async=True, precision=input_precision)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(wgmma_acc, ))
    else:
        acc = warpgroup_mma(a_smem, b_smem, acc, is_async=False, precision=input_precision)

    return ttgl.convert_layout(acc, ret_layout)


# ---- PPU dot dispatch ----


@gluon.jit
def tl_dot(
    a,
    b,
    acc=None,
    input_precision=None,
    allow_tf32=None,
    max_num_imprecise_acc=None,
    out_dtype=ttgl.float32,
):
    target: ttgl.constexpr = current_target()
    input_prec: ttgl.constexpr = _get_default_input_precision(allow_tf32, input_precision)
    max_imprecise: ttgl.constexpr = _get_default_max_num_imprecise_acc(a.type, b.type, max_num_imprecise_acc)
    num_warps: ttgl.constexpr = ttgl.num_warps()

    if _is_ppu0010(target):
        return tl_dot_mma(a, b, acc, input_prec, out_dtype, 1, mma_v1)
    elif _is_ppu0015(target):
        return tl_dot_mma(a, b, acc, input_prec, out_dtype, 2, mma_v2)
    elif _is_ppu0017(target):
        if tl_dot_wgmma_supported(a.type, b.type, num_warps, input_prec, max_imprecise, out_dtype):
            return tl_dot_wgmma(a, b, acc, input_prec, max_imprecise, out_dtype)
        else:
            return tl_dot_mma(a, b, acc, input_prec, out_dtype, 3, mma_v3)


# ---- PPU dot-scaled ----


@gluon.constexpr_function
def _scaled_native_supported(target, lhs_format, rhs_format):
    if _is_ppu0010(target):
        return False
    if lhs_format != rhs_format:
        return False
    if lhs_format == "e2m1":
        return True
    # fp8 scaled MMA is PPU0017 (MMA v3) only.
    return _is_ppu0017(target) and lhs_format in ("e4m3", "e5m2")


@gluon.jit
def tl_dot_scaled_native(lhs, lhs_scale, lhs_format, rhs, rhs_scale, rhs_format, acc, target: ttgl.constexpr):
    version: ttgl.constexpr = 2 if _is_ppu0015(target) else 3
    num_warps: ttgl.constexpr = ttgl.num_warps()
    mma_layout: ttgl.constexpr = ttgl.ppu.PPUMMADistributedLayout(version=[version, 0], warps_per_cta=[num_warps, 1],
                                                                  instr_shape=[16, 16])

    # _ops._mma_scaled converts operands/scales to the required DotOperand /
    # scale layouts internally, so blocked inputs are sufficient here.
    lhs = ttgl.convert_layout(lhs, default_blocked_layout(lhs.type.shape, num_warps))
    rhs = ttgl.convert_layout(rhs, default_blocked_layout(rhs.type.shape, num_warps))
    lhs_scale = ttgl.convert_layout(lhs_scale, default_blocked_layout(lhs_scale.type.shape, num_warps))
    rhs_scale = ttgl.convert_layout(rhs_scale, default_blocked_layout(rhs_scale.type.shape, num_warps))

    c_shape: ttgl.constexpr = lhs.shape[:-1] + [rhs.shape[-1]]
    if acc is None:
        ret_layout: ttgl.constexpr = default_blocked_layout(c_shape, num_warps)
        acc = ttgl.full(c_shape, 0.0, ttgl.float32, layout=mma_layout)
    else:
        ret_layout: ttgl.constexpr = acc.type.layout
        acc = ttgl.convert_layout(acc, mma_layout)

    if _is_ppu0015(target):
        result = mma_scaled_v2(lhs, lhs_scale, lhs_format, rhs, rhs_scale, rhs_format, acc)
    else:
        result = mma_scaled_v3(lhs, lhs_scale, lhs_format, rhs, rhs_scale, rhs_format, acc)
    return ttgl.convert_layout(result, ret_layout)


@gluon.jit
def tl_dot_scaled(
    lhs,
    lhs_scale,
    lhs_format,
    rhs,
    rhs_scale,
    rhs_format,
    acc=None,
    fast_math=False,
    lhs_k_pack=True,
    rhs_k_pack=True,
    out_dtype=ttgl.float32,
):
    target: ttgl.constexpr = current_target()
    native: ttgl.constexpr = _scaled_native_supported(target, lhs_format, rhs_format)
    use_native: ttgl.constexpr = native and (lhs_scale is not None) and (rhs_scale is not None)
    if use_native:
        return tl_dot_scaled_native(lhs, lhs_scale, lhs_format, rhs, rhs_scale, rhs_format, acc, target)
    else:
        return tl_dot_decomposed_block_scales_impl(
            tl_dot_scaled,
            tl_dot,
            lhs,
            lhs_scale,
            lhs_format,
            rhs,
            rhs_scale,
            rhs_format,
            acc=acc,
            fast_math=fast_math,
            lhs_k_pack=lhs_k_pack,
            rhs_k_pack=rhs_k_pack,
            out_dtype=out_dtype,
        )


# ---- PPU0017 AIU tensor descriptors ----


@gluon.jit
def tl_make_tensor_descriptor(base, shape, strides, block_shape, padding_option: ttgl.constexpr = "zero"):
    ttgl.static_assert(_is_ppu0017(current_target()), "tensor descriptors require PPU0017")
    layout: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for(block_shape, base.dtype.element_ty)
    return aiu.make_tensor_descriptor(base, shape, strides, block_shape, layout, padding_option)


@gluon.jit
def tl_load_tensor_descriptor(desc, offsets):
    smem = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout)
    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, desc.block_type.nbytes)
    aiu.async_load(desc, offsets, bar, smem)
    mbarrier.wait(bar, phase=0, deps=[smem])
    mbarrier.invalidate(bar)
    ret_layout: ttgl.constexpr = default_blocked_layout(desc.block_shape, ttgl.num_warps())
    return smem.load(ret_layout)


@gluon.jit
def tl_store_tensor_descriptor(desc, offsets, value):
    alloc = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout, value)
    fence_async_shared()
    aiu.async_copy_shared_to_global(desc, offsets, alloc)
    aiu.store_wait(0, read_only=False)
    alloc._keep_alive()


@gluon.constexpr_function
def get_gather_offsets_layout(num_warps):
    # async_tma_gather/scatter require >= 4 contiguous offset elements per thread
    # and offsets broadcast across each warp (lanes are free variables). A sliced
    # 2D blocked layout with threads_per_warp=[1, warp_size] satisfies both.
    parent = ttgl.BlockedLayout(size_per_thread=[4, 1], threads_per_warp=[1, get_num_threads_per_warp()],
                                warps_per_cta=[num_warps, 1], order=[0, 1])
    return ttgl.SliceLayout(1, parent)


@gluon.jit
def tl_gather_tensor_descriptor(desc, x_offsets, y_offset):
    shape: ttgl.constexpr = [x_offsets.shape[0], desc.block_shape[-1]]
    x_offsets = ttgl.convert_layout(x_offsets, get_gather_offsets_layout(ttgl.num_warps()))
    smem = ttgl.allocate_shared_memory(desc.dtype, shape, desc.layout)
    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, smem.nbytes_per_cta)
    aiu.async_gather(desc, x_offsets, y_offset, bar, smem)
    mbarrier.wait(bar, phase=0, deps=[smem])
    mbarrier.invalidate(bar)
    ret_layout: ttgl.constexpr = default_blocked_layout(shape, ttgl.num_warps())
    return smem.load(ret_layout)


@gluon.jit
def tl_scatter_tensor_descriptor(desc, value, x_offsets, y_offset):
    shape: ttgl.constexpr = [x_offsets.shape[0], desc.block_shape[-1]]
    x_offsets = ttgl.convert_layout(x_offsets, get_gather_offsets_layout(ttgl.num_warps()))
    alloc = ttgl.allocate_shared_memory(desc.dtype, shape, desc.layout, value)
    fence_async_shared()
    aiu.async_scatter(desc, x_offsets, y_offset, alloc)
    aiu.store_wait(0, read_only=False)
    alloc._keep_alive()


# ---- PPU obj dispatch ----


@gluon.jit
def tl_obj_store(obj, offsets, value):
    if isinstance(obj, aiu.tensor_descriptor):
        return tl_store_tensor_descriptor(obj, offsets, value)
    else:
        return obj.store(offsets, value)


@gluon.jit
def tl_obj_load(obj, offsets):
    if isinstance(obj, aiu.tensor_descriptor):
        return tl_load_tensor_descriptor(obj, offsets)
    else:
        return obj.load(offsets)


@gluon.jit
def tl_obj_gather(obj, x_offsets, y_offset):
    if isinstance(obj, aiu.tensor_descriptor):
        return tl_gather_tensor_descriptor(obj, x_offsets, y_offset)
    else:
        return obj.gather(x_offsets, y_offset)


@gluon.jit
def tl_obj_scatter(obj, value, x_offsets, y_offset):
    if isinstance(obj, aiu.tensor_descriptor):
        return tl_scatter_tensor_descriptor(obj, value, x_offsets, y_offset)
    else:
        return obj.scatter(value, x_offsets, y_offset)


# ---- PPU host-side descriptor ----


def convert_host_descriptor(desc):

    def torch_dtype_to_triton(dtype):
        import torch

        if dtype == torch.float8_e5m2:
            return ttgl.float8e5
        if dtype == torch.float8_e4m3fn:
            return ttgl.float8e4nv
        return getattr(ttgl, str(dtype).split(".")[1])

    from triton.tools.tensor_descriptor import TensorDescriptor

    assert isinstance(desc, TensorDescriptor)
    block_shape = desc.block_shape
    dtype = desc.base.dtype
    tensor = desc.base

    layout = ttgl.NVMMASharedLayout.get_default_for(block_shape, torch_dtype_to_triton(dtype))
    return gluon.ppu.ppu0017.TensorDescriptor(tensor, desc.shape, desc.strides, block_shape, layout)
