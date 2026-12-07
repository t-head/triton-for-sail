from ..._core import _unwrap_if_constexpr, builtin
from ..._layouts import SharedLinearLayout
from triton.language.core import int32

__all__ = ["get_default_layout", "aiu_load"]


def get_default_layout(num_warps, shape, element_bitwidth, order=None, cga_layout=None):
    from triton._C.libtriton.ppu import compute_aiu_shared_layout

    shape = [_unwrap_if_constexpr(s) for s in _unwrap_if_constexpr(shape)]
    order = _unwrap_if_constexpr(order)
    if order is None:
        order = list(range(len(shape)))[::-1]
    order = [_unwrap_if_constexpr(o) for o in order]
    cga_layout = _unwrap_if_constexpr(cga_layout)
    cga_layout = [[_unwrap_if_constexpr(v) for v in _unwrap_if_constexpr(basis)] for basis in cga_layout or []]
    offset_bases, block_bases, alignment, root_shape = compute_aiu_shared_layout(_unwrap_if_constexpr(num_warps), shape,
                                                                                 _unwrap_if_constexpr(element_bitwidth),
                                                                                 order, cga_layout)
    return SharedLinearLayout(offset_bases, block_bases, alignment), tuple(root_shape)


@builtin
def aiu_load(smem, pointer, coord, shape, _semantic=None):
    coord = [_semantic.make_scalar(_unwrap_if_constexpr(c), int32).handle for c in coord]
    shape = _semantic._convert_to_ir_values([_unwrap_if_constexpr(s) for s in shape])
    _semantic.builder.create_async_aiu_copy_global_to_local(smem.handle, pointer.handle, coord, shape, None)
