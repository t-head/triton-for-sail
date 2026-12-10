from pathlib import Path

import pytest
import triton


def pytest_collection_modifyitems(items):
    if triton.runtime.driver.active.get_current_target().arch != 90:
        return

    aiu_dir = Path(__file__).parent
    skip_marker = pytest.mark.skip(reason="AIU is not supported on PPU0017")
    for item in items:
        if aiu_dir in item.path.parents:
            item.add_marker(skip_marker)
