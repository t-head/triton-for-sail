import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_ppu
from triton.backends.driver import GPUDriver, expand_signature, wrap_handle_tensordesc_impl


def test_is_lazy():
    from importlib import reload
    reload(sys.modules["triton.runtime.driver"])
    reload(sys.modules["triton.runtime"])
    assert triton.runtime.driver._active is None
    assert triton.runtime.driver._default is None
    assert isinstance(triton.runtime.driver.active, getattr(triton.backends.driver, "DriverBase"))
    assert isinstance(triton.runtime.driver.default, getattr(triton.backends.driver, "DriverBase"))
    utils = triton.runtime.driver.active.utils  # noqa: F841


def test_profile_scratch_stream_zero_uses_default_stream(monkeypatch):

    class Scratch:

        def __init__(self):
            self.recorded_streams = []

        def record_stream(self, stream):
            self.recorded_streams.append(stream)

    class DeviceInterface:

        def __init__(self):
            self.default_stream_arg = None
            self.stream_args = []

        def ExternalStream(self, stream, device):
            raise AssertionError("stream 0 must use the default stream")

        def stream(self, stream):
            self.stream_args.append(stream)
            return stream

        def default_stream(self, device):
            self.default_stream_arg = device
            return self

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    zeros_calls = []

    def zeros(size, dtype, device):
        zeros_calls.append((size, dtype, device))
        return Scratch()

    device_interface = DeviceInterface()
    driver = SimpleNamespace(get_active_torch_device=lambda: "cuda:0", get_device_interface=lambda: device_interface)
    monkeypatch.setattr(torch, "zeros", zeros)

    scratch = GPUDriver.allocate_default_profile_scratch(driver, 16, 8, 0)

    assert device_interface.default_stream_arg == "cuda:0"
    assert device_interface.stream_args == [device_interface]
    assert zeros_calls == [(16, torch.int8, "cuda:0")]
    assert scratch.recorded_streams == []


def test_ppu_utility_cache_depends_on_linked_driver(monkeypatch):
    ppu = triton.backends.backends["ppu"]
    ppu_driver_module = importlib.import_module(ppu.driver.__module__)
    calls = {}
    compiled_module = SimpleNamespace(
        PyHGtensorMap=object(),
        load_binary=object(),
        unload_module=object(),
        get_device_properties=object(),
        hgOccupancyMaxActiveClusters=object(),
        set_printf_fifo_size=object(),
        fill_tma_descriptor=object(),
    )

    def fake_compile_module_from_src(**kwargs):
        calls[kwargs["libraries"][0]] = kwargs
        return compiled_module

    monkeypatch.setattr(ppu_driver_module, "compile_module_from_src", fake_compile_module_from_src)
    monkeypatch.setattr(ppu_driver_module, "library_dirs", lambda: [])
    monkeypatch.setattr(ppu_driver_module, "PyHGtensorMap", ppu_driver_module.PyHGtensorMap)
    driver_c = ppu_driver_module.Path(ppu_driver_module.os.path.join(ppu_driver_module.dirname, "driver.c")).read_text()

    had_instance = hasattr(ppu_driver_module.HggcUtils, "instance")
    original_instance = getattr(ppu_driver_module.HggcUtils, "instance", None)
    try:
        for linked_library in ("libhggc.so", "libfake_driver.so"):
            monkeypatch.setattr(ppu_driver_module, "lib_name", linked_library)
            monkeypatch.setattr(ppu_driver_module, "libraries", [linked_library])
            if hasattr(ppu_driver_module.HggcUtils, "instance"):
                del ppu_driver_module.HggcUtils.instance
            ppu_driver_module.HggcUtils()
            assert calls[linked_library]["src"] == f"// Linked driver: {linked_library}\n" + driver_c

        assert calls["libhggc.so"]["src"] != calls["libfake_driver.so"]["src"]
    finally:
        if hasattr(ppu_driver_module.HggcUtils, "instance"):
            del ppu_driver_module.HggcUtils.instance
        if had_instance:
            ppu_driver_module.HggcUtils.instance = original_instance


def test_ppu_llir_kernel_name_with_prefix():
    ppu = triton.backends.backends["ppu"]
    ppu_compiler_module = importlib.import_module(ppu.compiler.__module__)
    assert ppu_compiler_module.llir_get_kernel_name("define ppu_kernel void @matmul(") == "matmul"
    assert ppu_compiler_module.llir_get_kernel_name("define long_prefix_kernel void @scaled_dot(") == "scaled_dot"


@pytest.mark.skipif(not is_ppu(), reason="Requires the PPU backend")
@pytest.mark.parametrize("block_shape", [[], [16, 16, 16, 16, 16, 16]])
def test_ppu_tma_descriptor_rejects_invalid_rank(block_shape):
    ppu = triton.backends.backends["ppu"]
    ppu_driver_module = importlib.import_module(ppu.driver.__module__)
    utils = ppu_driver_module.HggcUtils()
    with pytest.raises(ValueError, match="rank must be between 1 and 5"):
        utils.fill_tma_descriptor(0, 0, 4, 0, block_shape, [32] * len(block_shape), [1] * len(block_shape), 0)


@pytest.mark.skipif(not is_ppu(), reason="Requires the PPU backend")
def test_ppu_tma_descriptor_reports_stride_type():
    ppu = triton.backends.backends["ppu"]
    ppu_driver_module = importlib.import_module(ppu.driver.__module__)
    utils = ppu_driver_module.HggcUtils()
    with pytest.raises(TypeError, match="stride must be an int"):
        utils.fill_tma_descriptor(0, 0, 4, 0, [16, 16], [32, 32], ["invalid", 1], 0)


def test_kernel_in_thread(device):
    # Test calling in a new thread sets a valid device context
    buf = torch.zeros((38016 * 1024, ), dtype=torch.float32, device=device)

    @triton.jit
    def _kernel(P, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offset = pid * BLOCK + tl.arange(0, BLOCK)

        p = tl.load(P + offset)
        tl.store(P + offset, p)

    def call_triton():
        N = buf.numel()
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"]), )
        _kernel[grid](buf, BLOCK=1024)
        getattr(torch, device).synchronize()

    call_triton()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(call_triton)
        future.result()


def test_expand_signature_with_aggregate_tensordesc():
    signature = (
        "i32",
        ("tensordesc<fp16[16,32]>", "i64"),
        "tensordesc_im2col<fp32[1,16],input_rank=4,'layout'>",
    )
    expanded = expand_signature(signature, [], "nvTmaDesc")

    assert expanded[0] == "i32"
    assert expanded[1] == ("*fp16", *["i64"] * 4, *["i1"] * 2, *["i32"] * 2, *["i64"] * 3)
    # input_rank=4 drives the number of shape/stride entries for im2col.
    assert expanded[2:] == ["*fp32", *["i64"] * 8, *["i1"] * 2, *["i32"] * 4, *["i64"] * 4]

    expanded = expand_signature(signature, [{}, {}], "nvTmaDesc")
    assert expanded[0] == "i32"
    assert expanded[1] == ("nvTmaDesc", *["i32"] * 2, *["i64"] * 3)
    assert expanded[2:] == ["nvTmaDesc", *["i32"] * 4, *["i64"] * 4]


def test_wrap_tensordesc_handles_aggregate_arguments():
    signature = {0: ("tensordesc<fp16[16,16]>", "i32"), 1: "i64", 2: "tensordesc<fp16[16,16]>"}
    outer_meta = {"tag": "outer"}
    launcher_calls = []

    def launcher(*args):
        launcher_calls.append(args)
        return "ok"

    def make_descriptor(arg, meta, base_args):
        return [("desc", arg, meta, base_args[0]), ("shape", arg)]

    wrapped = wrap_handle_tensordesc_impl(launcher, signature, [None, outer_meta], make_descriptor)
    assert wrapped("meta0", "meta1", (("A", 7), 9, "B")) == "ok"

    assert len(launcher_calls) == 1
    assert launcher_calls[0][0] == "meta0"
    assert launcher_calls[0][1] == "meta1"
    assert launcher_calls[0][2] == [
        (("desc", "A", None, "meta0"), ("shape", "A"), 7),
        9,
        ("desc", "B", outer_meta, "meta0"),
        ("shape", "B"),
    ]


def test_wrap_tensordesc_is_noop_without_tensordesc():

    def launcher(*args):
        return args

    wrapped = wrap_handle_tensordesc_impl(launcher, {0: "i32", 1: ("i64", "constexpr")}, None, lambda *_: [])
    assert wrapped is launcher
