import pytest


@pytest.fixture(autouse=True)
def _skip_aiu_on_unsupported_ppu():
    import torch
    from triton._internal_testing import is_ppu

    if is_ppu() and torch.cuda.get_device_capability() not in ((8, 0), (8, 9)):
        pytest.skip("AIU tests currently support only PPU1.0 and PPU1.5")
