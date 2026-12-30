from dataclasses import dataclass
from typing import List, Any
import triton.language as tl
from triton._utils import validate_block_shape, canonicalize_dtype, get_primitive_bitwidth, is_ppu_device
from triton.experimental.gluon.language._layouts import NVMMASharedLayout

__all__ = ["TensorDescriptor"]


def _is_ppu_0017_or_newer() -> bool:
    return is_ppu_device() and tl.target_info.cuda_capability_geq(9, 0)


def _validate_descriptor(tensor, shape, strides, layout, padding, round_f32_to_tf32, block_shape):
    rank = len(shape)
    assert len(strides) == rank, "strides rank mismatch"
    assert 0 < rank <= 5, "rank must be 1-5"
    assert tensor.data_ptr() % 16 == 0, "base must be 16-byte aligned"

    dtype_str = canonicalize_dtype(tensor.dtype)
    elem_bytes = get_primitive_bitwidth(dtype_str) // 8
    for stride in strides[:-1]:
        assert (stride * elem_bytes) % 16 == 0, "strides must be 16-byte aligned"
    for shape_dim in shape:
        assert shape_dim > 0, "shape must be positive"
    assert strides[-1] == 1, "Last dimension must be contiguous"
    assert isinstance(layout, NVMMASharedLayout), "Layout must be NVMMASharedLayout"
    assert padding == "zero" or padding == "nan", "Illegal value for padding"
    if padding == "nan":
        assert tensor.dtype.is_floating_point, "Padding option `nan` is only supported for floating point tensors"
    if round_f32_to_tf32:
        assert dtype_str == "fp32", "round_f32_to_tf32 is only supported for float32 tensors"
    assert elem_bytes * 8 == layout.element_bitwidth
    padding_factor = 2 if layout.fp4_padded else 1
    min_block = layout.swizzle_byte_width // (elem_bytes * padding_factor)
    assert block_shape[-1] >= min_block, \
        f"Expected block_shape[-1] to be at least {min_block} but got {block_shape[-1]}"
    if layout.fp4_padded:
        assert tensor.data_ptr() % 32 == 0, "For fp4_padded, base must 32-byte aligned"
        for stride in strides[:-1]:
            assert (stride * elem_bytes) % 32 == 0, "For fp4_padded, tensor strides must be 32-byte aligned"
        assert _is_ppu_0017_or_newer(), "fp4_padded requires PPU 1.7 or newer"
    assert not layout.fp4_padded or layout.swizzle_byte_width == 128, (
        f"FP4 padded operands must be swizzled with 128-byte width, but got {layout.swizzle_byte_width}")
    assert layout.element_bitwidth in [
        8, 16, 32
    ], f"tensor descriptor dtype must be 8, 16, or 32 bits, but got {layout.element_bitwidth}"
    return rank


@dataclass
class TensorDescriptor:
    base: Any
    shape: List[int]
    strides: List[int]
    block_shape: List[int]
    layout: NVMMASharedLayout
    padding: str = "zero"
    round_f32_to_tf32: bool = False

    def __post_init__(self):
        rank = len(self.shape)
        assert len(self.block_shape) == rank, f"tiled: block_shape must match rank {rank}"
        _validate_descriptor(
            self.base,
            self.shape,
            self.strides,
            self.layout,
            self.padding,
            self.round_f32_to_tf32,
            self.block_shape,
        )
        validate_block_shape(self.block_shape)

    @property
    def mode(self) -> str:
        return "tiled"

    def __mangle__(self):
        """Generate a type string matching the MLIR type (!ttng.tensordesc)."""
        dtype_str = canonicalize_dtype(self.base.dtype)
        block_shape_str = ','.join(map(str, self.block_shape))
        return f"tensordesc<{dtype_str}[{block_shape_str}],{repr(self.layout)}>"

    @staticmethod
    def from_tensor(tensor: Any, block_shape: List[int], layout: NVMMASharedLayout, padding="zero",
                    round_f32_to_tf32=False):
        """
        Create a TensorDescriptor from a tensor.

        Args:
            tensor: Input tensor
            block_shape: Block dimensions for the TMA copy (must match tensor rank).
            layout: NVMMASharedLayout for shared memory
            padding: "zero" (default) or "nan" for out-of-bounds padding
            round_f32_to_tf32: Round float32 to TF32 precision (default False)
        """
        return TensorDescriptor(
            tensor,
            tensor.shape,
            tensor.stride(),
            block_shape,
            layout,
            padding,
            round_f32_to_tf32,
        )
