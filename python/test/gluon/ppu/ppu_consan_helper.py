# ruff: noqa: E402
import sys
import os

os.environ["TRITON_INSTRUMENTATION_MODE"] = "consan"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
import triton
from triton import knobs
from triton.runtime._allocation import set_profile_allocator
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.ppu import ppu0010, ppu0017
from triton.experimental.gluon.ppu import ppu0017 as host_ppu0017
from triton.tools.triton_to_gluon_translator.common_helpers import default_blocked_layout

knobs.compilation.instrumentation_mode = "consan"
knobs.refresh_knobs()


def alloc_fn(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


set_profile_allocator(alloc_fn)
triton.set_allocator(alloc_fn)


def async_copy_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(32)

    @gluon.jit
    def kernel(inp_ptr, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
        shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        smem = ttgl.allocate_shared_memory(inp_ptr.dtype.element_ty, [2, XB, XB], shared)
        xindex = ttgl.arange(0, XB, layout=ttgl.SliceLayout(1, blocked))[:, None]
        yindex = ttgl.arange(0, XB, layout=ttgl.SliceLayout(0, blocked))[None, :]
        offs = xindex * XB + yindex
        ppu0010.async_copy.async_load(smem.index(0), inp_ptr + offs)
        ppu0010.async_copy.commit_group()
        ppu0010.async_copy.async_load(smem.index(1), inp_ptr + offs)
        ppu0010.async_copy.commit_group()
        ppu0010.async_copy.wait_group(2 if FAILURE else 1)
        ppu0010.async_copy.async_load(smem.index(0), inp_ptr + offs)
        ppu0010.async_copy.commit_group()
        ppu0010.async_copy.wait_group(0)

    inp = torch.randn((32, 32), device="cuda", dtype=torch.float16)
    kernel[(1, )](inp, FAILURE, XB, num_warps=4)


def aiu_async_load_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, out_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ppu0017.mbarrier.expect(bar, desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar, smem)
        if not FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        out_lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        val = smem.load(out_lay)
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        ttgl.store(out_ptr + offs_m * N + offs_n, val)
        if FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        ppu0017.mbarrier.invalidate(bar)

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, out, FAILURE, M, N, num_warps=4)


def aiu_async_store_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, a_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, lay))[None, :]
        val = ttgl.load(a_ptr + offs_m * N + offs_n)
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, M, N], desc.layout)
        smem.index(0).store(val)
        smem.index(1).store(val)
        ppu0017.fence_async_shared()
        ppu0017.aiu.async_copy_shared_to_global(desc, [0, 0], smem.index(0))
        ppu0017.aiu.async_copy_shared_to_global(desc, [0, 0], smem.index(1))
        ppu0017.aiu.store_wait(1, read_only=False)
        smem.index(0).store(val)
        if not FAILURE:
            ppu0017.aiu.store_wait(0, read_only=False)
        smem.index(1).store(val)
        ppu0017.aiu.store_wait(0, read_only=False)
        smem._keep_alive()

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.zeros_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(out, [64, 64], layout)
    kernel[(1, )](desc, a, FAILURE, M, N, num_warps=4)


def mbarrier_correct():

    @gluon.jit
    def kernel(out_ptr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float32, [64], smem_layout)
        bar = ppu0010.mbarrier.allocate_mbarrier()
        ppu0010.mbarrier.init(bar, count=1)
        ppu0010.mbarrier.arrive(bar)
        ppu0010.mbarrier.wait(bar, phase=0, deps=[smem])
        ppu0010.mbarrier.invalidate(bar)
        lay: ttgl.constexpr = default_blocked_layout([64], ttgl.num_warps())
        offs = ttgl.arange(0, 64, layout=lay)
        ttgl.store(out_ptr + offs, smem.load(lay))

    out = torch.zeros(64, device="cuda", dtype=torch.float32)
    kernel[(1, )](out, num_warps=4)


def mbarrier_deadlock_overarrival():

    @gluon.jit
    def kernel():
        bar = ppu0010.mbarrier.allocate_mbarrier()
        ppu0010.mbarrier.init(bar, count=1)
        ppu0010.mbarrier.arrive(bar)
        ppu0010.mbarrier.arrive(bar)
        ppu0010.mbarrier.wait(bar, phase=0)

    kernel[(1, )](num_warps=4)


def mbarrier_deadlock_underarrival():

    @gluon.jit
    def kernel():
        bar = ppu0010.mbarrier.allocate_mbarrier()
        ppu0010.mbarrier.init(bar, count=4)
        ppu0010.mbarrier.arrive(bar)
        ppu0010.mbarrier.wait(bar, phase=0)

    kernel[(1, )](num_warps=4)


def mbarrier_underflow():

    @gluon.jit
    def kernel():
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ppu0017.mbarrier.arrive(bar, count=3)

    kernel[(1, )](num_warps=4)


def mbarrier_use_without_init():
    USE_KIND = sys.argv[2]

    @gluon.jit
    def kernel(USE_KIND: ttgl.constexpr):
        bar = ppu0010.mbarrier.allocate_mbarrier(batch=1)
        if USE_KIND == "wait":
            ppu0010.mbarrier.wait(bar.index(0), phase=0)
        elif USE_KIND == "arrive":
            ppu0010.mbarrier.arrive(bar.index(0))
        elif USE_KIND == "invalidate":
            ppu0010.mbarrier.invalidate(bar.index(0))

    kernel[(1, )](USE_KIND, num_warps=4)


def mbarrier_use_after_invalidate():
    USE_KIND = sys.argv[2]

    @gluon.jit
    def kernel(USE_KIND: ttgl.constexpr):
        bar = ppu0010.mbarrier.allocate_mbarrier(batch=1)
        ppu0010.mbarrier.init(bar.index(0), count=1)
        ppu0010.mbarrier.invalidate(bar.index(0))
        if USE_KIND == "wait":
            ppu0010.mbarrier.wait(bar.index(0), phase=0)
        elif USE_KIND == "arrive":
            ppu0010.mbarrier.arrive(bar.index(0))

    kernel[(1, )](USE_KIND, num_warps=4)


def mbarrier_expect_without_init():

    @gluon.jit
    def kernel():
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=1)
        ppu0017.mbarrier.expect(bar.index(0), 8192)

    kernel[(1, )](num_warps=4)


def mbarrier_expect_after_invalidate():

    @gluon.jit
    def kernel():
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=1)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.invalidate(bar.index(0))
        ppu0017.mbarrier.expect(bar.index(0), 8192)

    kernel[(1, )](num_warps=4)


def mbarrier_reinit_requires_invalidate():
    WITH_INVALIDATE = sys.argv[2] == "True"

    @gluon.jit
    def kernel(WITH_INVALIDATE: ttgl.constexpr):
        bar = ppu0010.mbarrier.allocate_mbarrier(batch=1)
        ppu0010.mbarrier.init(bar.index(0), count=1)
        if WITH_INVALIDATE:
            ppu0010.mbarrier.invalidate(bar.index(0))
        ppu0010.mbarrier.init(bar.index(0), count=1)
        ppu0010.mbarrier.invalidate(bar.index(0))

    kernel[(1, )](WITH_INVALIDATE, num_warps=4)


def ws_store_wait_load_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_consumer(smem, ready_bar, done_bar, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        if not FAILURE:
            ppu0017.mbarrier.wait(ready_bar, phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        smem.index(1).store(val)
        ppu0017.mbarrier.arrive(done_bar, count=1)

    @gluon.jit
    def ws_producer(smem, ready_bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        smem.index(0).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
        ppu0017.mbarrier.arrive(ready_bar, count=1)

    @gluon.jit
    def kernel(output, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [2, XB], smem_layout)
        ready_bar = ppu0017.mbarrier.allocate_mbarrier()
        done_bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(ready_bar, count=1)
        ppu0017.mbarrier.init(done_bar, count=1)
        ttgl.warp_specialize([
            (ws_consumer, (smem, ready_bar, done_bar, FAILURE, XB)),
            (ws_producer, (smem, ready_bar, XB)),
        ], [4])
        ppu0017.mbarrier.wait(done_bar, phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(1).load(lay)
        ttgl.store(output + ttgl.arange(0, XB, layout=lay), val)

    output = torch.empty((64, ), dtype=torch.float16, device="cuda")
    kernel[(1, )](output, FAILURE, XB, num_warps=4)


def ws_load_wait_store_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_default(smem, bar, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        if not FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        smem.store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))

    @gluon.jit
    def ws_reader(smem, bar, out_ptr, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.load(lay)
        ppu0017.mbarrier.arrive(bar, count=1)
        ttgl.store(out_ptr + ttgl.arange(0, XB, layout=lay), val)

    @gluon.jit
    def kernel(out_ptr, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [XB], smem_layout)
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ttgl.warp_specialize([
            (ws_default, (smem, bar, FAILURE, XB)),
            (ws_reader, (smem, bar, out_ptr, XB)),
        ], [4])

    out = torch.empty((64, ), dtype=torch.float16, device="cuda")
    kernel[(1, )](out, FAILURE, XB, num_warps=4)


def ws_deadlock_two_partitions():

    @gluon.jit
    def ws_default(bar0, bar1):
        ppu0017.mbarrier.wait(bar0, phase=0)

    @gluon.jit
    def ws_1(bar0, bar1):
        ppu0017.mbarrier.wait(bar1, phase=0)

    @gluon.jit
    def kernel():
        bar0 = ppu0017.mbarrier.allocate_mbarrier()
        bar1 = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar0, count=1)
        ppu0017.mbarrier.init(bar1, count=1)
        ttgl.warp_specialize([
            (ws_default, (bar0, bar1)),
            (ws_1, (bar0, bar1)),
        ], [4])

    kernel[(1, )](num_warps=4)


def ws_deadlock_different_phases():

    @gluon.jit
    def ws_default(bar):
        ppu0017.mbarrier.wait(bar, phase=0)
        ppu0017.mbarrier.arrive(bar, count=1)

    @gluon.jit
    def ws_1(bar):
        ppu0017.mbarrier.wait(bar, phase=1)

    @gluon.jit
    def kernel():
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ppu0017.mbarrier.arrive(bar, count=1)
        ttgl.warp_specialize([
            (ws_default, (bar, )),
            (ws_1, (bar, )),
        ], [4])

    kernel[(1, )](num_warps=4)


def ws_two_loads_two_bars_kernel():
    MISSING_BAR = sys.argv[2]
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_default(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(bar.index(0), count=1)
        smem.index(1).store(val)

    @gluon.jit
    def ws_1(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(bar.index(1), count=1)
        smem.index(2).store(val)

    @gluon.jit
    def ws_2(smem, bar, MISSING_BAR: ttgl.constexpr, XB: ttgl.constexpr):
        if MISSING_BAR != "1":
            ppu0017.mbarrier.wait(bar.index(0), phase=0)
        if MISSING_BAR != "2":
            ppu0017.mbarrier.wait(bar.index(1), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        smem.index(0).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
        ppu0017.mbarrier.arrive(bar.index(2), count=1)

    @gluon.jit
    def kernel(output, MISSING_BAR: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [3, XB], smem_layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=3)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ppu0017.mbarrier.init(bar.index(2), count=1)
        ttgl.warp_specialize([
            (ws_default, (smem, bar, XB)),
            (ws_1, (smem, bar, XB)),
            (ws_2, (smem, bar, MISSING_BAR, XB)),
        ], [4, 4])
        ppu0017.mbarrier.wait(bar.index(2), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ttgl.store(output + ttgl.arange(0, XB, layout=lay), val)

    output = torch.empty((64, ), dtype=torch.float16, device="cuda")
    kernel[(1, )](output, MISSING_BAR, XB, num_warps=4)


def ws_two_loads_one_bar_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_default(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(bar.index(0), count=1)
        smem.index(1).store(val)

    @gluon.jit
    def ws_1(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(bar.index(0), count=1)
        smem.index(2).store(val)

    @gluon.jit
    def ws_2(smem, bar, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        if not FAILURE:
            ppu0017.mbarrier.wait(bar.index(0), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        smem.index(0).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
        ppu0017.mbarrier.arrive(bar.index(1), count=1)

    @gluon.jit
    def kernel(output, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [3, XB], smem_layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        ppu0017.mbarrier.init(bar.index(0), count=2)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ttgl.warp_specialize([
            (ws_default, (smem, bar, XB)),
            (ws_1, (smem, bar, XB)),
            (ws_2, (smem, bar, FAILURE, XB)),
        ], [4, 4])
        ppu0017.mbarrier.wait(bar.index(1), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ttgl.store(output + ttgl.arange(0, XB, layout=lay), val)

    output = torch.empty((64, ), dtype=torch.float16, device="cuda")
    kernel[(1, )](output, FAILURE, XB, num_warps=4)


def ws_load_ordering_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_producer(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        phase = 0
        for _ in range(10):
            ppu0017.mbarrier.wait(bar.index(2), phase=phase)
            phase = (phase + 1) % 2
            smem.index(0).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
            ppu0017.mbarrier.arrive(bar.index(0), count=1)
            smem.index(1).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
            ppu0017.mbarrier.arrive(bar.index(1), count=1)

    @gluon.jit
    def ws_consumer(smem, bar, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        acc = ttgl.zeros([XB], ttgl.float16, lay)
        phase = 0
        for _ in range(10):
            ppu0017.mbarrier.wait(bar.index(0), phase=phase)
            val = smem.index(1 if FAILURE else 0).load(lay)
            ppu0017.mbarrier.wait(bar.index(1), phase=phase)
            phase = (phase + 1) % 2
            ppu0017.mbarrier.arrive(bar.index(2), count=1)
            acc = acc + val
        smem.index(2).store(acc)

    @gluon.jit
    def kernel(FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [3, XB], smem_layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=3)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ppu0017.mbarrier.init(bar.index(2), count=1)
        ppu0017.mbarrier.arrive(bar.index(2), count=1)
        ttgl.warp_specialize([
            (ws_producer, (smem, bar, XB)),
            (ws_consumer, (smem, bar, FAILURE, XB)),
        ], [4])

    kernel[(1, )](FAILURE, XB, num_warps=4)


def ws_different_warp_sizes_kernel():
    MISSING_BAR = sys.argv[2]
    XB: ttgl.constexpr = ttgl.constexpr(256)

    @gluon.jit
    def ws_default(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(bar.index(0), count=1)
        smem.index(1).store(val)

    @gluon.jit
    def ws_1(smem, bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = ttgl.BlockedLayout([4], [32], [2], [0])
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(bar.index(1), count=1)
        smem.index(2).store(val)

    @gluon.jit
    def ws_2(smem, bar, MISSING_BAR: ttgl.constexpr, XB: ttgl.constexpr):
        if MISSING_BAR != "1":
            ppu0017.mbarrier.wait(bar.index(0), phase=0)
        if MISSING_BAR != "2":
            ppu0017.mbarrier.wait(bar.index(1), phase=0)
        lay: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [8], [0])
        smem.index(0).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
        ppu0017.mbarrier.arrive(bar.index(2), count=1)

    @gluon.jit
    def kernel(output, MISSING_BAR: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [3, XB], smem_layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=3)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ppu0017.mbarrier.init(bar.index(2), count=1)
        ttgl.warp_specialize([
            (ws_default, (smem, bar, XB)),
            (ws_1, (smem, bar, XB)),
            (ws_2, (smem, bar, MISSING_BAR, XB)),
        ], [2, 8])
        ppu0017.mbarrier.wait(bar.index(2), phase=0)
        lay: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
        val = smem.index(0).load(lay)
        ttgl.store(output + ttgl.arange(0, XB, layout=lay), val)

    output = torch.empty((256, ), dtype=torch.float16, device="cuda")
    kernel[(1, )](output, MISSING_BAR, XB, num_warps=4)


def ws_two_producers_two_consumers_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_producer0(smem, ready_bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        smem.index(0).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
        ppu0017.mbarrier.arrive(ready_bar.index(0), count=1)

    @gluon.jit
    def ws_producer1(smem, ready_bar, XB: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        smem.index(1).store(ttgl.arange(0, XB, layout=lay).to(ttgl.float16))
        ppu0017.mbarrier.arrive(ready_bar.index(1), count=1)

    @gluon.jit
    def ws_consumer0(smem, ready_bar, done_bar, out_ptr, XB: ttgl.constexpr):
        ppu0017.mbarrier.wait(ready_bar.index(0), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(0).load(lay)
        ppu0017.mbarrier.arrive(done_bar.index(0), count=1)
        ttgl.store(out_ptr + ttgl.arange(0, XB, layout=lay), val)

    @gluon.jit
    def ws_consumer1(smem, ready_bar, done_bar, out_ptr, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        if not FAILURE:
            ppu0017.mbarrier.wait(ready_bar.index(1), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB], ttgl.num_warps())
        val = smem.index(1).load(lay)
        ppu0017.mbarrier.arrive(done_bar.index(1), count=1)
        ttgl.store(out_ptr + XB + ttgl.arange(0, XB, layout=lay), val)

    @gluon.jit
    def kernel(out_ptr, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [2, XB], smem_layout)
        ready_bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        done_bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        ppu0017.mbarrier.init(ready_bar.index(0), count=1)
        ppu0017.mbarrier.init(ready_bar.index(1), count=1)
        ppu0017.mbarrier.init(done_bar.index(0), count=1)
        ppu0017.mbarrier.init(done_bar.index(1), count=1)
        ttgl.warp_specialize([
            (ws_producer0, (smem, ready_bar, XB)),
            (ws_producer1, (smem, ready_bar, XB)),
            (ws_consumer0, (smem, ready_bar, done_bar, out_ptr, XB)),
            (ws_consumer1, (smem, ready_bar, done_bar, out_ptr, FAILURE, XB)),
        ], [4, 4, 4])
        ppu0017.mbarrier.wait(done_bar.index(0), phase=0)
        ppu0017.mbarrier.wait(done_bar.index(1), phase=0)

    out = torch.empty((128, ), dtype=torch.float16, device="cuda")
    kernel[(1, )](out, FAILURE, XB, num_warps=4)


def ws_async_copy_cross_partition_kernel():
    FAILURE = sys.argv[2] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(32)

    @gluon.jit
    def ws_default(smem, inp_ptr, sync_bar, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
        xindex = ttgl.arange(0, XB, layout=ttgl.SliceLayout(1, blocked))[:, None]
        yindex = ttgl.arange(0, XB, layout=ttgl.SliceLayout(0, blocked))[None, :]
        offs = xindex * XB + yindex
        ppu0010.async_copy.async_load(smem, inp_ptr + offs)
        ppu0010.async_copy.commit_group()
        if not FAILURE:
            ppu0010.async_copy.wait_group(0)
        ppu0017.mbarrier.arrive(sync_bar, count=1)

    @gluon.jit
    def ws_1(smem, inp_ptr, sync_bar, XB: ttgl.constexpr):
        ppu0017.mbarrier.wait(sync_bar, phase=0)
        blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
        xindex = ttgl.arange(0, XB, layout=ttgl.SliceLayout(1, blocked))[:, None]
        yindex = ttgl.arange(0, XB, layout=ttgl.SliceLayout(0, blocked))[None, :]
        offs = xindex * XB + yindex
        ppu0010.async_copy.async_load(smem, inp_ptr + offs)
        ppu0010.async_copy.commit_group()
        ppu0010.async_copy.wait_group(0)

    @gluon.jit
    def kernel(inp_ptr, FAILURE: ttgl.constexpr, XB: ttgl.constexpr):
        shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [XB, XB], shared)
        sync_bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(sync_bar, count=1)
        ttgl.warp_specialize([
            (ws_default, (smem, inp_ptr, sync_bar, FAILURE, XB)),
            (ws_1, (smem, inp_ptr, sync_bar, XB)),
        ], [4])

    inp = torch.randn((32, 32), device="cuda", dtype=torch.float16)
    kernel[(1, )](inp, FAILURE, XB, num_warps=4)


def aliasing_shared_visibility_kernel():
    MISSING_BAR = sys.argv[2] == "True"
    OVERLAP = sys.argv[3] == "True"
    XB: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def writer(alias0, bar, OVERLAP: ttgl.constexpr, XB: ttgl.constexpr):
        if OVERLAP:
            lay: ttgl.constexpr = default_blocked_layout([XB, XB * 2], ttgl.num_warps())
            vals = ttgl.full([XB, XB * 2], 42.0, ttgl.float16, lay)
        else:
            lay: ttgl.constexpr = default_blocked_layout([XB, XB], ttgl.num_warps())
            vals = ttgl.full([XB, XB], 42.0, ttgl.float16, lay)
        alias0.store(vals)
        ppu0017.mbarrier.arrive(bar.index(0), count=1)

    @gluon.jit
    def reader(alias1, dummy, bar, MISSING_BAR: ttgl.constexpr, XB: ttgl.constexpr):
        if not MISSING_BAR:
            ppu0017.mbarrier.wait(bar.index(0), phase=0)
        lay: ttgl.constexpr = default_blocked_layout([XB, XB], ttgl.num_warps())
        val = alias1.load(lay)
        dummy.store(val)

    @gluon.jit
    def kernel(MISSING_BAR: ttgl.constexpr, OVERLAP: ttgl.constexpr, XB: ttgl.constexpr):
        smem_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0, 1])
        smem = ttgl.allocate_shared_memory(ttgl.float16, [XB, XB * 2], smem_layout)
        smem2 = ttgl.allocate_shared_memory(ttgl.float16, [XB, XB], smem_layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=1)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        alias0 = smem if OVERLAP else smem.slice(0, XB, dim=1)
        alias1 = smem.slice(XB, XB, dim=1)
        ttgl.warp_specialize([
            (writer, (alias0, bar, OVERLAP, XB)),
            (reader, (alias1, smem2, bar, MISSING_BAR, XB)),
        ], [4])

    kernel[(1, )](MISSING_BAR, OVERLAP, XB, num_warps=4)


def aiu_expect_bytes_mismatch_kernel():
    EXPECT_DELTA = int(sys.argv[2])
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, out_ptr, EXPECT_DELTA: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ppu0017.mbarrier.expect(bar, desc.block_type.nbytes + EXPECT_DELTA)
        ppu0017.aiu.async_load(desc, [0, 0], bar, smem)
        ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        ppu0017.mbarrier.invalidate(bar)
        out_lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        val = smem.load(out_lay)
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        ttgl.store(out_ptr + offs_m * N + offs_n, val)

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, out, EXPECT_DELTA, M, N, num_warps=4)


def ws_deadlock_exempt_when_aiu_signals_kernel():
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def ws_default(desc, smem, bar):
        ppu0017.mbarrier.expect(bar.index(0), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(0), smem.index(0))
        ppu0017.mbarrier.wait(bar.index(0), phase=0)

    @gluon.jit
    def ws_1(desc, smem, bar):
        ppu0017.mbarrier.expect(bar.index(1), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(1), smem.index(1))
        ppu0017.mbarrier.wait(bar.index(1), phase=0)

    @gluon.jit
    def kernel(desc, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, M, N], desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ttgl.warp_specialize([
            (ws_default, (desc, smem, bar)),
            (ws_1, (desc, smem, bar)),
        ], [4])

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, M, N, num_warps=4)


def aiu_async_load_2bufs_1bar_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, out_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, M, N], desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ppu0017.mbarrier.expect(bar, 2 * desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar, smem.index(0))
        ppu0017.aiu.async_load(desc, [0, 0], bar, smem.index(1))
        if not FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        out_lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        val = smem.index(0).load(out_lay)
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        ttgl.store(out_ptr + offs_m * N + offs_n, val)
        if FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        ppu0017.mbarrier.invalidate(bar)

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, out, FAILURE, M, N, num_warps=4)


def aiu_async_gather_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)
    NROWS: ttgl.constexpr = ttgl.constexpr(16)

    @gluon.jit
    def kernel(a_ptr, out_ptr, x_off_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr,
               NROWS: ttgl.constexpr):
        num_warps: ttgl.constexpr = ttgl.num_warps()
        layout: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([NROWS, N], ttgl.float16)
        desc = ppu0017.aiu.make_tensor_descriptor(a_ptr, [M, N], [N, 1], [1, N], layout)
        parent: ttgl.constexpr = ttgl.BlockedLayout([4, 1], [1, 32], [num_warps, 1], [0, 1])
        off_lay: ttgl.constexpr = ttgl.SliceLayout(1, parent)
        x_offsets = ttgl.load(x_off_ptr + ttgl.arange(0, NROWS, layout=off_lay))
        smem = ttgl.allocate_shared_memory(desc.dtype, [NROWS, N], desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier()
        ppu0017.mbarrier.init(bar, count=1)
        ppu0017.mbarrier.expect(bar, smem.nbytes_per_cta)
        ppu0017.aiu.async_gather(desc, x_offsets, 0, bar, smem)
        if not FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        out_lay: ttgl.constexpr = default_blocked_layout([NROWS, N], num_warps)
        val = smem.load(out_lay)
        offs_m = ttgl.arange(0, NROWS, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        ttgl.store(out_ptr + offs_m * N + offs_n, val)
        if FAILURE:
            ppu0017.mbarrier.wait(bar, phase=0, deps=[smem])
        ppu0017.mbarrier.invalidate(bar)

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty((16, 64), device="cuda", dtype=torch.float16)
    x_off = torch.arange(16, device="cuda", dtype=torch.int32) * 2
    kernel[(1, )](a, out, x_off, FAILURE, M, N, NROWS, num_warps=4)


def aiu_async_scatter_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)
    NROWS: ttgl.constexpr = ttgl.constexpr(16)

    @gluon.jit
    def kernel(out_ptr, a_ptr, x_off_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr,
               NROWS: ttgl.constexpr):
        num_warps: ttgl.constexpr = ttgl.num_warps()
        layout: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([NROWS, N], ttgl.float16)
        desc = ppu0017.aiu.make_tensor_descriptor(out_ptr, [M, N], [N, 1], [1, N], layout)
        parent: ttgl.constexpr = ttgl.BlockedLayout([4, 1], [1, 32], [num_warps, 1], [0, 1])
        off_lay: ttgl.constexpr = ttgl.SliceLayout(1, parent)
        x_offsets = ttgl.load(x_off_ptr + ttgl.arange(0, NROWS, layout=off_lay))
        in_lay: ttgl.constexpr = default_blocked_layout([NROWS, N], num_warps)
        offs_m = ttgl.arange(0, NROWS, layout=ttgl.SliceLayout(1, in_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, in_lay))[None, :]
        val = ttgl.load(a_ptr + offs_m * N + offs_n)
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, NROWS, N], desc.layout)
        smem.index(0).store(val)
        smem.index(1).store(val)
        ppu0017.fence_async_shared()
        ppu0017.aiu.async_scatter(desc, x_offsets, 0, smem.index(0))
        ppu0017.aiu.async_scatter(desc, x_offsets, 0, smem.index(1))
        ppu0017.aiu.store_wait(1, read_only=False)
        smem.index(0).store(val)
        if not FAILURE:
            ppu0017.aiu.store_wait(0, read_only=False)
        smem.index(1).store(val)
        ppu0017.aiu.store_wait(0, read_only=False)
        smem._keep_alive()

    a = torch.randn((16, 64), device="cuda", dtype=torch.float16)
    out = torch.zeros((64, 64), device="cuda", dtype=torch.float16)
    x_off = torch.arange(16, device="cuda", dtype=torch.int32) * 2
    kernel[(1, )](out, a, x_off, FAILURE, M, N, NROWS, num_warps=4)


def aiu_async_atomic_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, a_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, lay))[None, :]
        val = ttgl.load(a_ptr + offs_m * N + offs_n)
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, M, N], desc.layout)
        smem.index(0).store(val)
        smem.index(1).store(val)
        ppu0017.fence_async_shared()
        ppu0017.aiu.async_atomic_add(desc, [0, 0], smem.index(0))
        ppu0017.aiu.async_atomic_add(desc, [0, 0], smem.index(1))
        ppu0017.aiu.store_wait(1, read_only=False)
        smem.index(0).store(val)
        if not FAILURE:
            ppu0017.aiu.store_wait(0, read_only=False)
        smem.index(1).store(val)
        ppu0017.aiu.store_wait(0, read_only=False)
        smem._keep_alive()

    a = torch.randint(-100, 100, (64, 64), device="cuda", dtype=torch.int32)
    out = torch.zeros((64, 64), device="cuda", dtype=torch.int32)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.int32)
    desc = host_ppu0017.TensorDescriptor.from_tensor(out, [64, 64], layout)
    kernel[(1, )](desc, a, FAILURE, M, N, num_warps=4)


def aiu_async_load_interleave_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, out_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, M, N], desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ppu0017.mbarrier.expect(bar.index(0), desc.block_type.nbytes)
        ppu0017.mbarrier.expect(bar.index(1), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(0), smem.index(0))
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(1), smem.index(1))
        ppu0017.mbarrier.wait(bar.index(0), phase=0, deps=[smem.index(0)])
        if not FAILURE:
            ppu0017.mbarrier.wait(bar.index(1), phase=0, deps=[smem.index(1)])
        out_lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        ttgl.store(out_ptr + offs_m * N + offs_n, smem.index(0).load(out_lay))
        ttgl.store(out_ptr + offs_m * N + offs_n, smem.index(1).load(out_lay))
        ppu0017.mbarrier.invalidate(bar.index(0))
        ppu0017.mbarrier.invalidate(bar.index(1))

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, out, FAILURE, M, N, num_warps=4)


def aiu_wait_tracks_only_waited_barrier_kernel():
    FAILURE = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, out_ptr, FAILURE: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, [2, M, N], desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ppu0017.mbarrier.expect(bar.index(0), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(0), smem.index(0))
        ppu0017.mbarrier.expect(bar.index(1), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(1), smem.index(1))
        ppu0017.mbarrier.wait(bar.index(1), phase=0)
        out_lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        if FAILURE:
            val = smem.index(0).load(out_lay)
        else:
            val = smem.index(1).load(out_lay)
        ttgl.store(out_ptr + offs_m * N + offs_n, val)
        if not FAILURE:
            ppu0017.mbarrier.wait(bar.index(0), phase=0)
        ppu0017.mbarrier.invalidate(bar.index(0))
        ppu0017.mbarrier.invalidate(bar.index(1))

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, out, FAILURE, M, N, num_warps=4)


def aiu_wait_does_not_publish_overwritten_row_kernel():
    WAIT_LATEST = sys.argv[2] == "True"
    M: ttgl.constexpr = ttgl.constexpr(64)
    N: ttgl.constexpr = ttgl.constexpr(64)

    @gluon.jit
    def kernel(desc, out_ptr, WAIT_LATEST: ttgl.constexpr, M: ttgl.constexpr, N: ttgl.constexpr):
        smem = ttgl.allocate_shared_memory(desc.dtype, [M, N], desc.layout)
        bar = ppu0017.mbarrier.allocate_mbarrier(batch=2)
        ppu0017.mbarrier.init(bar.index(0), count=1)
        ppu0017.mbarrier.init(bar.index(1), count=1)
        ppu0017.mbarrier.expect(bar.index(0), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(0), smem)
        ppu0017.mbarrier.wait(bar.index(0), phase=0, deps=[smem])
        ppu0017.mbarrier.expect(bar.index(1), desc.block_type.nbytes)
        ppu0017.aiu.async_load(desc, [0, 0], bar.index(1), smem)
        if WAIT_LATEST:
            ppu0017.mbarrier.wait(bar.index(1), phase=0, deps=[smem])
        out_lay: ttgl.constexpr = default_blocked_layout([M, N], ttgl.num_warps())
        offs_m = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, out_lay))[:, None]
        offs_n = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, out_lay))[None, :]
        ttgl.store(out_ptr + offs_m * N + offs_n, smem.load(out_lay))
        if not WAIT_LATEST:
            ppu0017.mbarrier.wait(bar.index(1), phase=0, deps=[smem])
        ppu0017.mbarrier.invalidate(bar.index(0))
        ppu0017.mbarrier.invalidate(bar.index(1))

    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    layout = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.float16)
    desc = host_ppu0017.TensorDescriptor.from_tensor(a, [64, 64], layout)
    kernel[(1, )](desc, out, WAIT_LATEST, M, N, num_warps=4)


if __name__ == "__main__":
    tests = {
        "async_copy_kernel": async_copy_kernel,
        "aiu_async_load_kernel": aiu_async_load_kernel,
        "aiu_async_store_kernel": aiu_async_store_kernel,
        "mbarrier_correct": mbarrier_correct,
        "mbarrier_deadlock_overarrival": mbarrier_deadlock_overarrival,
        "mbarrier_deadlock_underarrival": mbarrier_deadlock_underarrival,
        "mbarrier_underflow": mbarrier_underflow,
        "mbarrier_use_without_init": mbarrier_use_without_init,
        "mbarrier_use_after_invalidate": mbarrier_use_after_invalidate,
        "mbarrier_expect_without_init": mbarrier_expect_without_init,
        "mbarrier_expect_after_invalidate": mbarrier_expect_after_invalidate,
        "mbarrier_reinit_requires_invalidate": mbarrier_reinit_requires_invalidate,
        "ws_store_wait_load_kernel": ws_store_wait_load_kernel,
        "ws_load_wait_store_kernel": ws_load_wait_store_kernel,
        "ws_deadlock_two_partitions": ws_deadlock_two_partitions,
        "ws_deadlock_different_phases": ws_deadlock_different_phases,
        "ws_two_loads_two_bars_kernel": ws_two_loads_two_bars_kernel,
        "ws_two_loads_one_bar_kernel": ws_two_loads_one_bar_kernel,
        "ws_load_ordering_kernel": ws_load_ordering_kernel,
        "ws_different_warp_sizes_kernel": ws_different_warp_sizes_kernel,
        "ws_two_producers_two_consumers_kernel": ws_two_producers_two_consumers_kernel,
        "ws_async_copy_cross_partition_kernel": ws_async_copy_cross_partition_kernel,
        "aliasing_shared_visibility_kernel": aliasing_shared_visibility_kernel,
        "aiu_expect_bytes_mismatch_kernel": aiu_expect_bytes_mismatch_kernel,
        "ws_deadlock_exempt_when_aiu_signals_kernel": ws_deadlock_exempt_when_aiu_signals_kernel,
        "aiu_async_load_2bufs_1bar_kernel": aiu_async_load_2bufs_1bar_kernel,
        "aiu_async_gather_kernel": aiu_async_gather_kernel,
        "aiu_async_scatter_kernel": aiu_async_scatter_kernel,
        "aiu_async_atomic_kernel": aiu_async_atomic_kernel,
        "aiu_async_load_interleave_kernel": aiu_async_load_interleave_kernel,
        "aiu_wait_tracks_only_waited_barrier_kernel": aiu_wait_tracks_only_waited_barrier_kernel,
        "aiu_wait_does_not_publish_overwritten_row_kernel": aiu_wait_does_not_publish_overwritten_row_kernel,
    }
    tests[sys.argv[1]]()
    torch.cuda.synchronize()
