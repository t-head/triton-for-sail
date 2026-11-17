from __future__ import annotations

from triton.experimental.gluon.language._core import builtin, _unwrap_if_constexpr

__all__ = ["barrier"]


def arrive(relaxed: bool = False):
    """Not supported on PPU: no lowering for cluster_arrive yet."""
    raise NotImplementedError(
        "cluster.arrive is not supported on PPU yet.")


def wait():
    """Not supported on PPU: no lowering for cluster_wait yet."""
    raise NotImplementedError(
        "cluster.wait is not supported on PPU yet.")


@builtin
def barrier(relaxed: bool = False, _semantic=None):
    """
    Barrier that synchronizes across the CTA cluster.

    Args:
        relaxed (bool): Whether to use relaxed arrival semantics. Defaults to
            False.
    """
    relaxed = _unwrap_if_constexpr(relaxed)
    _semantic.builder.create_ppu_cluster_barrier(relaxed)
