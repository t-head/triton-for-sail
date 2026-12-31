"""Opt-in, single-CTA AIU writer selection for PPU0015.

Launch a kernel with ``aiu_layout_policy="static"`` for one compilation
using the pressure heuristic for K-packed MXFP4 dots. The default policy
leaves the existing layout unchanged. No policy benchmarks the kernel.

For experiments, "auto" ranks writers in TTIR. The TTGIR policies "planner",
"planner_writer" and "planner_joint" use dot operand layouts and reader cost.
They respectively change one mapping, keep one mapping but change its writer,
or consider each eligible load independently.

A nonempty ``aiu_plans`` overrides the policy for the whole kernel. Supply one
entry per optimized TTIR aiu_load in walk order, for example
``aiu_plans="64x1x4,default"``. Entries are "default", "auto", or a legal
swizzle width in bytes, warp count along C and warp count along W joined by x.
The optional ``bulk_reader_plan=1`` requests the alternate reader globally.
With that reader, "static" leaves the default writers unchanged.

JIT compilation distinguishes these options. The autotuner does not include
backend launch kwargs in its in-memory or on-disk winner key. When switching
policies, put them in separate ``triton.Config`` entries or distinguish them
with a kernel argument in the autotuning key.
"""
from dataclasses import dataclass
from typing import Tuple

from triton._C.libtriton import ir, ppu


@dataclass(frozen=True)
class Writer:
    code: int
    layout: int
    active_warps: int
    copy_rounds: int
    interleaved_bits: int
    default: bool

    @property
    def spec(self) -> str:
        return f"{self.code >> 16}x{(self.code >> 8) & 255}x{self.code & 255}"

    @property
    def cost(self) -> Tuple[int, ...]:
        # Compare schedules of one operand, never different tiles. For power-of-two
        # grids, doubling copy rounds and splitting another outer address bit each
        # count as one step. Prefer contiguous outer traversal on a tie.
        steps = (self.copy_rounds.bit_length() - 1) + self.interleaved_bits
        # Breaking a 128-byte channel into two panels also doubles the
        # number of panel transfers, even if more warps issue them together.
        width = self.code >> 16
        return (-self.active_warps, steps + int(width == 64), self.interleaved_bits, -width, int(not self.default),
                self.code)


def _group(records):
    groups = {}
    for record in records:
        writer = Writer(**record)
        groups.setdefault(writer.layout, []).append(writer)
    return tuple(
        sorted((tuple(sorted(group, key=lambda w: w.cost)) for group in groups.values()),
               key=lambda group: group[0].cost))


def enumerate_layouts(shape, element_bits, order, num_warps):
    """Return ranked groups of writers, one group per distinct SharedLinear mapping.

    The default entry represents the legacy writer. Narrow panels only
    have this entry, since they require a padded allocation root.
    """
    records = ppu.enumerate_aiu_writers(num_warps, list(shape), element_bits, list(order))
    return _group(records)


def planner_options():
    """Bounded search independent of operand count. The baseline is first."""
    yield {}
    for policy in ("planner", "planner_writer", "planner_joint"):
        yield dict(aiu_layout_policy=policy)


def mxfp4_fixed_options(shape, tile, *, num_warps, num_stages, reordered, device, sms, a_order=(1, 0), b_order=(0, 1)):
    """Choose launch kwargs for an existing dense K-packed MXFP4 GEMM config.

    Pass (M, N, K), (BM, BN, BK) and the actual launch parameters. The
    default AIU orders require K-contiguous A[M, K/2] and B[K/2, N].
    For other layouts pass both loads' actual orders, fastest dimension first.
    Requires one CTA per full output tile, FP32 accumulation and two AIU loads
    in A, B order. Scales are contiguous E8M0 per 32 elements, either direct
    or reordered in groups of 128 rows. Call before JIT, only when the caller
    has no explicit layout or reader overrides. No tile search or timing.

    Raise ValueError for malformed arguments. Return no overrides for partial
    tiles, other operand orders, or configurations outside the measured scope.
    """
    if any(not isinstance(dims, (list, tuple)) or len(dims) != 3 for dims in (shape, tile)):
        raise ValueError("Expected (M, N, K) and (BM, BN, BK)")
    if type(reordered) is not bool or not isinstance(device, str) or any(
            type(x) is not int or x <= 0 for x in (*shape, *tile, num_warps, num_stages, sms)):
        raise ValueError("Expected positive integers, a boolean scale format and a device name")
    for order in (a_order, b_order):
        if (not isinstance(order, (list, tuple)) or len(order) != 2 or any(type(i) is not int for i in order)
                or sorted(order) != [0, 1]):
            raise ValueError("Expected a permutation of (0, 1) for each operand order")
    if device != "ZW-M890P2" or sms != 39 or tuple(a_order) != (1, 0) or tuple(b_order) != (0, 1):
        return {}
    m, n, k = shape
    bm, bn, bk = tile
    if bk != 256 or num_warps != 4 or m % bm or n % bn or k % bk:
        return {}
    blocks = (m // bm) * (n // bn)
    if (bm, bn) == (128, 128):
        if num_stages > 3 or (not reordered and num_stages == 2):
            return {}
        # With one wave or less, avoid the extra copy rounds for reordered scales.
        if reordered and num_stages > 1 and blocks <= sms:
            return {}
        return {"aiu_layout_policy": "static"}
    # Rectangular tiles never reach the pressure threshold. Only override
    # the writers for measured grids with spare shared slots.
    if reordered or (bm, bn) not in ((64, 128), (128, 64)) or num_stages not in (3, 4):
        return {}
    if m % 128 or n % 128 or k % 512:
        return {}
    min_blocks, min_k = (16, 512) if num_stages == 3 else (32, 1024)
    if min_blocks <= blocks <= 96 and min_k <= k <= 3072:
        return {"aiu_plans": "128x1x2,128x1x2"}
    return {}


def tuning_plans(operands, num_warps, *, full=False):
    """Yield aiu_plans strings for (shape, element_bits, order) in TTIR order.

    Start with the baseline and change one load at a time. Also try the
    joint static winner. Full keeps every writer for each individual load.
    """
    operands = tuple(operands)
    baseline = ["default"] * len(operands)
    joint = baseline.copy()
    yield ""
    for index, (shape, bits, order) in enumerate(operands):
        groups = enumerate_layouts(shape, bits, order, num_warps)
        if not groups:
            continue
        best = groups[0][0]
        if not best.default:
            joint[index] = best.spec
        for group in groups:
            base = next((w for w in group if w.default), None)
            for writer in group:
                if writer.default:
                    continue
                # Keep a reduced-warp control with the original memory mapping.
                control = base and writer.active_warps * 2 == base.active_warps
                if not full and writer != group[0] and not control:
                    continue
                specs = baseline.copy()
                specs[index] = writer.spec
                yield ",".join(specs)
    if joint.count("default") < len(joint) - 1:
        yield ",".join(joint)


def apply_plans(mod, options):
    loads = []
    mod.walk(lambda op: loads.append(op) if op.get_name() == "tt.aiu_load" else None)
    specs = options.aiu_plans.split(",") if options.aiu_plans else [options.aiu_layout_policy] * len(loads)
    if len(specs) != len(loads):
        raise ValueError(f"Expected {len(loads)} AIU plans in TTIR walk order")
    updates = []
    for index, (op, spec) in enumerate(zip(loads, specs)):
        if spec == "default":
            continue
        groups = _group(ppu.aiu_writers_for_load(op, options.num_warps))
        if spec == "auto":
            if not groups or groups[0][0].default:
                continue
            selected = groups[0][0]
        else:
            legal = {w.spec: w for group in groups for w in group}
            if spec not in legal:
                raise ValueError(f"Invalid AIU plan {spec!r} for load {index}, "
                                 f"shape {op.get_result(0).get_shape()}. Legal plans: {sorted(legal)}")
            selected = legal[spec]
            if selected.default and len(legal) == 1:
                continue
        updates.append((op, selected.code))
    # Validate all requests before mutating the module.
    if not updates:
        return
    builder = ir.builder(mod.context)
    for op, code in updates:
        op.get_result(0).set_attr("ppu.aiu_plan", builder.get_int32_attr(code))
