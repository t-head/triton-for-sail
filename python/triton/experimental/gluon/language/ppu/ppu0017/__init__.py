from __future__ import annotations
from triton.compiler.code_generator import unflatten_ir_values
from ..ppu0010 import async_copy
from .. import _ops
from .._layouts import PPUMMADistributedLayout
from . import aiu, cluster, mbarrier
from ... import _core
from ..._core import _unwrap_if_constexpr

from typing import List, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    from triton._C.libtriton import ir

__all__ = [
    "aiu",
    "async_copy",
    "async_store",
    "cluster",
    "mma_scaled",
    "fence_async_shared",
    "mbarrier",
    "mma_v3",
    "warpgroup_mma",
    "warpgroup_mma_scaled",
    "warpgroup_mma_wait",
]


@_core.builtin
def mma_v3(a, b, acc, input_precision=None, _semantic=None):
    input_precision = _unwrap_if_constexpr(input_precision)
    return _ops._mma([3, 0], a, b, acc, input_precision, _semantic)


@_core.builtin
def mma_scaled(a, a_scale, a_type, b, b_scale, b_type, acc, _semantic=None):
    """
    Perform a warp-level block-scaled matrix multiply-accumulate on PPU0017.

    acc = (a * a_scale) @ (b * b_scale) + acc

    Supported precision (PPU0017, MMA v3): fp4 (``e2m1``, mxfp4 with e8m0
    scales or nvfp4 with e4m3 scales) and fp8 (``e4m3`` / ``e5m2``, e8m0
    scales). Mixed fp4/fp8 is not supported.

    Args:
        a (tensor): LHS operand. For ``e2m1``: packed uint8 ``[M, K // 2]``
            (two elements per byte, first in lower bits). For fp8: ``[M, K]``.
        a_scale (tensor): Scale for ``a``, shape ``[M, K // group]`` row-major
            (group=32 for mxfp4/fp8 e8m0, group=16 for nvfp4 e4m3).
        a_type (str): Element type of ``a``; one of ``"e2m1"``, ``"e4m3"``, ``"e5m2"``.
        b (tensor): RHS operand. For ``e2m1``: packed uint8 ``[K // 2, N]``.
            For fp8: ``[K, N]``.
        b_scale (tensor): Scale for ``b``, shape ``[N, K // group]`` row-major
            (do NOT transpose).
        b_type (str): Element type of ``b``; one of ``"e2m1"``, ``"e4m3"``, ``"e5m2"``.
        acc (tensor): fp32 accumulator ``[M, N]`` with a
            ``PPUMMADistributedLayout(version=[3, 0], instr_shape=[16, 16])``.
    """
    a = _unwrap_if_constexpr(a)
    a_scale = _unwrap_if_constexpr(a_scale)
    b = _unwrap_if_constexpr(b)
    b_scale = _unwrap_if_constexpr(b_scale)
    acc = _unwrap_if_constexpr(acc)
    return _ops._mma_scaled(a, a_scale, a_type, b, b_scale, b_type, acc, _semantic)


def _check(cond, msg_fn, category=ValueError):
    if not cond:
        raise category(msg_fn())


@_core.builtin
def fence_async_shared(cluster=False, _semantic=None):
    """
    Issue a fence to complete asynchronous shared memory operations.

    Args:
        cluster (bool): Whether to fence across cluster. Defaults to False.
    """
    cluster = _core._unwrap_if_constexpr(cluster)
    _semantic.builder.create_ppu_fence_async_shared(cluster)


# async_store maps to the TMA local-to-global copy
async_store = aiu.async_store


class warpgroup_mma_accumulator_type(_core.base_type):
    tensor_type: _core.dtype

    def __init__(self, tensor_type: _core.dtype):
        self.tensor_type = tensor_type

    def __str__(self) -> str:
        return f"warpgroup_mma_accumulator<{self.tensor_type}>"

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple[warpgroup_mma_accumulator, int]:
        return warpgroup_mma_accumulator(handles[cursor], self.tensor_type), cursor + 1

    def _flatten_ir_types(self, builder: ir.builder, out: List[ir.type]) -> None:
        self.tensor_type._flatten_ir_types(builder, out)

    def __eq__(self, other) -> bool:
        return type(self) is type(other) and self.tensor_type == other.tensor_type

    def mangle(self) -> str:
        return f"FT{self.tensor_type.mangle()}FT"


class warpgroup_mma_accumulator(_core.base_value):
    handle: ir.value
    type: warpgroup_mma_accumulator_type

    def __init__(self, handle, tensor_type: _core.dtype):
        self.handle = handle
        self.type = warpgroup_mma_accumulator_type(tensor_type)

    def _set_name(self, builder: ir.builder, name: str) -> None:
        self.handle.set_loc(builder.create_name_loc(name, self.handle.get_loc()))

    def _flatten_ir(self, handles: List[ir.value]) -> None:
        handles.append(self.handle)


@_core.builtin
def warpgroup_mma_init(value, _semantic=None):
    assert isinstance(value, _core.tensor)
    return warpgroup_mma_accumulator(value.handle, value.type)


@_core.builtin
def warpgroup_mma(a, b, acc, *, use_acc=True, precision=None, max_num_imprecise_acc=None, is_async=False,
                  _semantic=None):
    """
    Perform warpgroup MMA (Tensor Core) operations.
    acc = a * b + (acc if use_acc else 0)

    Args:
        a (tensor or shared_memory_descriptor): Left hand side operand.
        b (shared_memory_descriptor): Right hand side operand.
        acc (tensor): Accumulator tensor.
        use_acc (bool): Whether to use the initial value of the accumulator. Defaults to True.
        precision (str, optional): Dot input precision. Defaults to builder default.
        max_num_imprecise_acc (int): Max imprecise accumulations. Used for fp8 -> fp32 dot. Determines how many accumulation are done in limited precision. Defaults to None, which means no upcasting is done.
        is_async (bool): Whether operation is asynchronous. Defaults to False.

    Returns:
        tensor or warpgroup_mma_accumulator: Returns the result if synchronous, or a token to load the value once computed if asynchronous.
    """
    use_acc = _semantic.to_tensor(use_acc)

    if precision is None:
        precision = _semantic.builder.options.default_dot_input_precision
    precision = _core._unwrap_if_constexpr(precision)

    precision = _semantic._str_to_dot_input_precision(precision)

    K = a.type.shape[-1]
    if max_num_imprecise_acc is None:
        if a.dtype.is_fp8() and b.dtype.is_fp8():
            max_num_imprecise_acc = _semantic.builder.options.max_num_imprecise_acc_default
        else:
            max_num_imprecise_acc = 0
    else:
        if a.dtype.is_fp8() and b.dtype.is_fp8() and max_num_imprecise_acc > K:
            raise ValueError(f"max_num_imprecise_acc ({max_num_imprecise_acc}) must be <= K ({K})")

    max_num_imprecise_acc = _core._unwrap_if_constexpr(max_num_imprecise_acc)
    is_async = _core._unwrap_if_constexpr(is_async)
    if is_async:
        raise NotImplementedError("PPU async WGMMA is not yet supported; use is_async=False")

    handle = _semantic.builder.create_ppu_warpgroup_mma(a.handle, b.handle, acc.handle, use_acc.handle, precision,
                                                        max_num_imprecise_acc, is_async)
    tensor_ty = acc.type.tensor_type if isinstance(acc, warpgroup_mma_accumulator) else acc.type
    if is_async:
        return warpgroup_mma_accumulator(handle, tensor_ty)
    else:
        return _core.tensor(handle, tensor_ty)


@_core.builtin
def warpgroup_mma_wait(num_outstanding=0, deps=None, _semantic=None):
    """
    Wait until `num_outstanding` or less warpgroup MMA operations are in-flight.


    Args:
        num_outstanding (int): Number of outstanding warpgroup MMA operations to wait for. Defaults to 0.
        deps (Sequence[tensor]): List of dependencies that need to be kept alive while the mma is unfinished.
    """
    if deps is None:
        raise ValueError("warpgroup_mma_wait deps must be given")
    deps_handles = [x.handle for x in deps] if deps is not None else []
    num_outstanding = _core._unwrap_if_constexpr(num_outstanding)
    results = _semantic.builder.create_ppu_warpgroup_mma_wait(deps_handles, num_outstanding)
    result_types = [dep.type.tensor_type if isinstance(dep, warpgroup_mma_accumulator) else dep.type for dep in deps]
    results = unflatten_ir_values(results, result_types)
    if len(deps) == 1:
        return next(results)
    return tuple(results)


@_core.builtin
def warpgroup_mma_scaled(a, b, acc, a_scale, b_scale, a_type, b_type, *, use_acc=True, max_num_imprecise_acc=None,
                         is_async=False, _semantic=None):
    """
    Perform warpgroup block-scaled MMA (MX) operations.
    acc = (a * a_scale) * (b * b_scale) + (acc if use_acc else 0)

    Args:
        a (shared_memory_descriptor): Left hand side operand.
        b (shared_memory_descriptor): Right hand side operand.
        acc (tensor): Accumulator tensor.
        a_scale (tensor): Scale factor for operand A.
        b_scale (tensor): Scale factor for operand B.
        a_type (str): Element type of operand A. One of {"e2m1", "e4m3", "e5m2"}.
        b_type (str): Element type of operand B. One of {"e2m1", "e4m3", "e5m2"}.
        use_acc (bool): Whether to use the initial value of the accumulator. Defaults to True.
        max_num_imprecise_acc (int): Max imprecise accumulations for fp8 -> fp32 dot. Defaults to None.
        is_async (bool): Whether operation is asynchronous. Defaults to False.

    Returns:
        tensor or warpgroup_mma_accumulator: Returns the result if synchronous, or a token to load the value once computed if asynchronous.
    """
    use_acc = _semantic.to_tensor(use_acc)

    allowed_formats = {"e2m1", "e4m3", "e5m2"}
    a_type = _unwrap_if_constexpr(a_type)
    b_type = _unwrap_if_constexpr(b_type)
    _check(a_type in allowed_formats, lambda: f"Unsupported a_type: {a_type}")
    _check(b_type in allowed_formats, lambda: f"Unsupported b_type: {b_type}")
    a_type = _semantic._str_to_fp_type(a_type)
    b_type = _semantic._str_to_fp_type(b_type)

    K = a.type.shape[-1]
    if max_num_imprecise_acc is None:
        if a.dtype.is_fp8() and b.dtype.is_fp8():
            max_num_imprecise_acc = _semantic.builder.options.max_num_imprecise_acc_default
        else:
            max_num_imprecise_acc = 0
    else:
        if a.dtype.is_fp8() and b.dtype.is_fp8() and max_num_imprecise_acc > K:
            raise ValueError(f"max_num_imprecise_acc ({max_num_imprecise_acc}) must be <= K ({K})")
    max_num_imprecise_acc = _unwrap_if_constexpr(max_num_imprecise_acc)
    is_async = _unwrap_if_constexpr(is_async)
    if is_async:
        raise NotImplementedError("PPU async WGMMA is not yet supported; use is_async=False")

    a_scale = _unwrap_if_constexpr(a_scale)
    b_scale = _unwrap_if_constexpr(b_scale)
    acc_ty = acc.type.tensor_type if isinstance(acc, warpgroup_mma_accumulator) else acc.type
    mma = acc_ty.layout
    _check(
        isinstance(mma, PPUMMADistributedLayout) and mma.version == [4, 0],
        lambda: f"warpgroup_mma_scaled requires acc with PPUMMADistributedLayout version [4, 0], got {mma}")
    a_scale = _semantic.convert_layout(a_scale, _ops._wgmma_dot_scaled_scale_layout(mma, 0, list(a_scale.shape)))
    b_scale = _semantic.convert_layout(b_scale, _ops._wgmma_dot_scaled_scale_layout(mma, 1, list(b_scale.shape)))

    handle = _semantic.builder.create_ppu_warpgroup_mma_scaled(a.handle, b.handle, acc.handle, a_scale.handle,
                                                               b_scale.handle, a_type, b_type, use_acc.handle,
                                                               max_num_imprecise_acc, is_async)
    tensor_ty = acc.type.tensor_type if isinstance(acc, warpgroup_mma_accumulator) else acc.type
    if is_async:
        return warpgroup_mma_accumulator(handle, tensor_ty)
    else:
        return _core.tensor(handle, tensor_ty)
