# ruff: noqa: E402
import pytest
import subprocess
import sys
import os

from triton._internal_testing import is_ppu_0010_or_newer, is_ppu_0017

pytestmark = pytest.mark.skipif(not is_ppu_0017(), reason="ConSan currently only supports PPU0017")


def _run_consan_subprocess(test_name, *args, timeout=120):
    """Run a ConSan test kernel in a subprocess and return captured stderr.

    The subprocess pipe captures all stderr output including messages
    flushed during process exit.
    """
    helper_script = os.path.join(os.path.dirname(__file__), "ppu_consan_helper.py")
    proc = subprocess.Popen(
        [sys.executable, helper_script, test_name] + [str(a) for a in args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, stderr = proc.communicate()
    return stderr.decode(errors="replace")


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_async_copy(FAILURE):
    """
    Async copy with commit_group/wait_group. FAILURE=True uses wait_group(2)
    instead of wait_group(1), so smem[0] is reused before its copy completes.
    """
    stderr_str = _run_consan_subprocess("async_copy_kernel", FAILURE)

    if FAILURE:
        assert "Accessing buffer with pending access" in stderr_str, \
            f"Expected 'Accessing buffer with pending access' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_load(FAILURE):
    """
    AIU async load (global->shared) tracked by an mbarrier. FAILURE=True skips
    the mbarrier.wait before reading smem, leaving outstanding writes.
    """
    stderr_str = _run_consan_subprocess("aiu_async_load_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_store(FAILURE):
    """
    AIU async store (shared->global) with partial store_wait. FAILURE=True skips
    the second store_wait(0) so smem[1] is written while its store is pending.
    """
    stderr_str = _run_consan_subprocess("aiu_async_store_kernel", FAILURE)

    if FAILURE:
        assert "Accessing buffer with pending access" in stderr_str, \
            f"Expected 'Accessing buffer with pending access' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_gather(FAILURE):
    """
    AIU async gather (global->shared) tracked by an mbarrier. FAILURE=True skips
    the mbarrier.wait before reading smem, leaving outstanding writes.
    """
    stderr_str = _run_consan_subprocess("aiu_async_gather_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_scatter(FAILURE):
    """
    AIU async scatter (shared->global) with partial store_wait. FAILURE=True skips
    the second store_wait(0) so smem[1] is written while its scatter is pending.
    """
    stderr_str = _run_consan_subprocess("aiu_async_scatter_kernel", FAILURE)

    if FAILURE:
        assert "Accessing buffer with pending access" in stderr_str, \
            f"Expected 'Accessing buffer with pending access' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_atomic(FAILURE):
    """
    AIU async atomic reduce (shared->global) with partial store_wait. FAILURE=True
    skips the second store_wait(0) so smem[1] is written while its reduce is pending.
    """
    stderr_str = _run_consan_subprocess("aiu_async_atomic_kernel", FAILURE)

    if FAILURE:
        assert "Accessing buffer with pending access" in stderr_str, \
            f"Expected 'Accessing buffer with pending access' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_load_interleave(FAILURE):
    """
    Two AIU async loads with separate barriers and buffers. FAILURE=True skips
    the wait on bar[1], so reading smem[1] has outstanding writes.
    """
    stderr_str = _run_consan_subprocess("aiu_async_load_interleave_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_wait_tracks_only_waited_barrier(FAILURE):
    """
    Two loads tracked by separate barriers; only bar[1] is waited. FAILURE=True
    reads smem[0] (tracked by the unwaited bar[0]), triggering outstanding writes.
    """
    stderr_str = _run_consan_subprocess("aiu_wait_tracks_only_waited_barrier_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("WAIT_LATEST", [True, False])
def test_consan_aiu_wait_does_not_publish_overwritten_row(WAIT_LATEST):
    """
    Two loads overwrite the same buffer via separate barriers. Waiting on the
    latest barrier (WAIT_LATEST=True) is clean; waiting on the stale bar[0] while
    bar[1]'s write is outstanding triggers a violation.
    """
    stderr_str = _run_consan_subprocess("aiu_wait_does_not_publish_overwritten_row_kernel", WAIT_LATEST)

    if not WAIT_LATEST:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
def test_consan_mbarrier_correct():
    """
    Positive test: a correctly initialized mbarrier with arrive/wait/invalidate
    and a protected shared-memory access must not trigger any ConSan violation.
    """
    stderr_str = _run_consan_subprocess("mbarrier_correct")

    assert "device-side assert" not in stderr_str, \
        f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
def test_consan_mbarrier_deadlock_overarrival():
    """
    ConSan detects a deadlock caused by over-arrival on an mbarrier: the barrier
    is initialized for count=1 but arrived twice before the wait.
    """
    stderr_str = _run_consan_subprocess("mbarrier_deadlock_overarrival")

    assert "Deadlock detected" in stderr_str, f"Expected 'Deadlock detected' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
def test_consan_mbarrier_deadlock_underarrival():
    """
    ConSan detects a deadlock caused by under-arrival: the barrier expects
    count=4 but only one arrival occurs before the wait.
    """
    stderr_str = _run_consan_subprocess("mbarrier_deadlock_underarrival")

    assert "Deadlock detected" in stderr_str, f"Expected 'Deadlock detected' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
def test_consan_mbarrier_underflow():
    """
    ConSan detects a barrier arrive underflow when arriving with count=3 on a
    barrier initialized for count=1.
    """
    stderr_str = _run_consan_subprocess("mbarrier_underflow")

    assert "Barrier arrive underflow" in stderr_str, \
        f"Expected 'Barrier arrive underflow' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
@pytest.mark.parametrize("USE_KIND", ["wait", "arrive", "invalidate"])
def test_consan_mbarrier_use_without_init(USE_KIND):
    """
    ConSan detects using an mbarrier (wait/arrive/invalidate) before it has been
    initialized.
    """
    stderr_str = _run_consan_subprocess("mbarrier_use_without_init", USE_KIND)

    assert "Barrier used before initialization or after invalidation" in stderr_str, \
        f"Expected 'Barrier used before initialization or after invalidation' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
@pytest.mark.parametrize("USE_KIND", ["wait", "arrive"])
def test_consan_mbarrier_use_after_invalidate(USE_KIND):
    """
    ConSan detects using an mbarrier (wait/arrive) after it has been invalidated.
    """
    stderr_str = _run_consan_subprocess("mbarrier_use_after_invalidate", USE_KIND)

    assert "Barrier used before initialization or after invalidation" in stderr_str, \
        f"Expected 'Barrier used before initialization or after invalidation' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
def test_consan_mbarrier_expect_without_init():
    """
    ConSan detects expect (tx-count, PPU0017-only) on an mbarrier before init.
    """
    stderr_str = _run_consan_subprocess("mbarrier_expect_without_init")

    assert "Barrier used before initialization or after invalidation" in stderr_str, \
        f"Expected 'Barrier used before initialization or after invalidation' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
def test_consan_mbarrier_expect_after_invalidate():
    """
    ConSan detects expect (tx-count, PPU0017-only) on an mbarrier after invalidate.
    """
    stderr_str = _run_consan_subprocess("mbarrier_expect_after_invalidate")

    assert "Barrier used before initialization or after invalidation" in stderr_str, \
        f"Expected 'Barrier used before initialization or after invalidation' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0010_or_newer(), reason="Requires PPU0010 or newer")
@pytest.mark.parametrize("WITH_INVALIDATE", [False, True])
def test_consan_mbarrier_reinit_requires_invalidate(WITH_INVALIDATE):
    """
    Re-initializing an mbarrier requires prior invalidation. WITH_INVALIDATE=False
    triggers a ConSan violation; True is clean.
    """
    stderr_str = _run_consan_subprocess("mbarrier_reinit_requires_invalidate", WITH_INVALIDATE)

    if not WITH_INVALIDATE:
        assert "Barrier re-initialized without prior invalidation" in stderr_str, \
            f"Expected 'Barrier re-initialized without prior invalidation' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_ws_store_wait_load(FAILURE):
    """
    Producer stores to smem and signals ready_bar. Consumer conditionally waits
    on ready_bar before reading smem. FAILURE=True skips the wait, triggering
    an error.
    """
    stderr_str = _run_consan_subprocess("ws_store_wait_load_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_ws_load_wait_store(FAILURE):
    """
    Reader loads from smem and signals bar. Default partition conditionally
    waits on bar before writing to smem. FAILURE=True skips the wait,
    triggering an error.
    """
    stderr_str = _run_consan_subprocess("ws_load_wait_store_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
def test_consan_ws_deadlock_two_partitions():
    """
    ConSan detects a deadlock when two warp-specialize partitions each wait on
    separate barriers that nobody ever arrives on.
    """
    stderr_str = _run_consan_subprocess("ws_deadlock_two_partitions")

    assert "Deadlock detected" in stderr_str, f"Expected 'Deadlock detected' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
def test_consan_ws_deadlock_different_phases():
    """
    Positive test: ConSan does NOT report a false deadlock when two partitions
    wait on different phases of the same barrier.
    """
    stderr_str = _run_consan_subprocess("ws_deadlock_different_phases")

    assert "device-side assert" not in stderr_str, \
        f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("MISSING_BAR", ["none", "1", "2"])
def test_consan_ws_two_loads_two_bars(MISSING_BAR):
    """
    Two reader partitions load smem[0] via separate barriers; a writer partition
    skips one of the two waits. MISSING_BAR="1"/"2" leaves an outstanding read
    when the writer stores smem[0]; "none" is clean.
    """
    stderr_str = _run_consan_subprocess("ws_two_loads_two_bars_kernel", MISSING_BAR)

    if MISSING_BAR != "none":
        assert "Buffer being accessed has outstanding reads" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding reads' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_ws_two_loads_one_bar(FAILURE):
    """
    Two reader partitions load smem[0] via a single shared barrier; the writer
    partition skips the wait. FAILURE=True leaves outstanding reads when the
    writer stores smem[0]; False is clean.
    """
    stderr_str = _run_consan_subprocess("ws_two_loads_one_bar_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding reads" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding reads' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_ws_load_ordering(FAILURE):
    """
    Looped producer/consumer: producer stores smem[0] then smem[1], signalling
    bar[0] then bar[1]. FAILURE=True reads smem[1] after only waiting bar[0],
    leaving an outstanding write; False reads smem[0] and is clean.
    """
    stderr_str = _run_consan_subprocess("ws_load_ordering_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("MISSING_BAR", ["none", "1", "2"])
def test_consan_ws_different_warp_sizes(MISSING_BAR):
    """
    Three partitions with different warp counts (4, 2, 8) share smem[0]. The
    8-warp writer skips one of two reader barriers. MISSING_BAR="1"/"2" leaves
    outstanding reads; "none" is clean.
    """
    stderr_str = _run_consan_subprocess("ws_different_warp_sizes_kernel", MISSING_BAR)

    if MISSING_BAR != "none":
        assert "Buffer being accessed has outstanding reads" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding reads' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_ws_two_producers_two_consumers(FAILURE):
    """
    Two producer partitions write smem[0]/smem[1] via separate ready barriers;
    two consumer partitions read them. FAILURE=True skips consumer1's wait on
    ready[1], leaving an outstanding write on smem[1]; False is clean.
    """
    stderr_str = _run_consan_subprocess("ws_two_producers_two_consumers_kernel", FAILURE)

    if FAILURE:
        assert ("Buffer being accessed has outstanding writes" in stderr_str
                or "Buffer being accessed has outstanding reads" in stderr_str), \
            f"Expected an outstanding read/write violation in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_ws_async_copy_cross_partition(FAILURE):
    """
    Two partitions async_copy into the same smem buffer (commit-tracked, no AIU
    barrier). FAILURE=True skips wait_group in ws_default, leaving its commit
    outstanding when ws_1 accesses the buffer; ConSan detects the cross-partition
    pending access. False clears the commit via wait_group first.
    """
    stderr_str = _run_consan_subprocess("ws_async_copy_cross_partition_kernel", FAILURE)

    if FAILURE:
        assert "Accessing buffer with pending access" in stderr_str, \
            f"Expected 'Accessing buffer with pending access' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("MISSING_BAR", [True, False])
@pytest.mark.parametrize("OVERLAP", [True, False])
def test_consan_aliasing_shared_visibility(MISSING_BAR, OVERLAP):
    """
    Aliased shared-memory subviews: writer stores alias0, reader loads alias1.
    Only MISSING_BAR=True and OVERLAP=True (alias0 covers alias1's region and the
    reader skips the barrier) triggers an outstanding-access violation; all other
    combinations are clean.
    """
    stderr_str = _run_consan_subprocess("aliasing_shared_visibility_kernel", MISSING_BAR, OVERLAP)

    if MISSING_BAR and OVERLAP:
        assert "Buffer being accessed has outstanding" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("EXPECT_DELTA", [-16, 16], ids=["under", "over"])
def test_consan_aiu_expect_bytes_mismatch(EXPECT_DELTA):
    """
    AIU async load whose mbarrier.expect tx-count is off by EXPECT_DELTA bytes.
    The barrier never completes, so ConSan reports a deadlock (under/over).
    """
    stderr_str = _run_consan_subprocess("aiu_expect_bytes_mismatch_kernel", EXPECT_DELTA)

    assert "Deadlock detected" in stderr_str, f"Expected 'Deadlock detected' in stderr, got:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
def test_consan_ws_deadlock_exempt_when_aiu_signals():
    """
    Positive test: two partitions each wait on a barrier completed by an AIU
    async load's tx-count (no explicit arrive). ConSan must NOT report a false
    deadlock when the TMA-like transfer signals the barrier.
    """
    stderr_str = _run_consan_subprocess("ws_deadlock_exempt_when_aiu_signals_kernel")

    assert "device-side assert" not in stderr_str, \
        f"Unexpected ConSan violation in stderr:\n{stderr_str}"


@pytest.mark.skipif(not is_ppu_0017(), reason="Requires PPU0017")
@pytest.mark.parametrize("FAILURE", [True, False])
def test_consan_aiu_async_load_2bufs_1bar(FAILURE):
    """
    Two AIU async loads sharing one mbarrier. ConSan must detect outstanding
    writes when the wait is skipped (FAILURE=True).
    """
    stderr_str = _run_consan_subprocess("aiu_async_load_2bufs_1bar_kernel", FAILURE)

    if FAILURE:
        assert "Buffer being accessed has outstanding writes" in stderr_str, \
            f"Expected 'Buffer being accessed has outstanding writes' in stderr, got:\n{stderr_str}"
    else:
        assert "device-side assert" not in stderr_str, \
            f"Unexpected ConSan violation in stderr:\n{stderr_str}"