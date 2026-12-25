import pytest
import torch
from triton._internal_testing import is_ppu


def pytest_configure(config):
    # If pytest-sugar is not active, enable instafail
    if not config.pluginmanager.hasplugin("sugar"):
        config.option.instafail = True


def pytest_collection_modifyitems(items):
    if is_ppu() and torch.cuda.get_device_capability() not in ((8, 0), (8, 9)):
        marker = pytest.mark.skip(reason="AIU tests currently support only PPU1.0 and PPU1.5")
        for item in items:
            if "ppu" in item.path.parts and "aiu" in item.path.parts:
                item.add_marker(marker)


@pytest.fixture
def with_allocator():
    import triton
    from triton.runtime._allocation import NullAllocator
    from triton._internal_testing import default_alloc_fn

    triton.set_allocator(default_alloc_fn)
    try:
        yield
    finally:
        triton.set_allocator(NullAllocator())
