import triton

import os
import pathlib
import hashlib
import pytest
from triton._internal_testing import is_cuda, is_ppu
from triton._instrumentation import instrument, is_enabled, register_instrumentation, unregister_instrumentation


def test_instrumentation_mode():
    options = {"instrumentation_mode": "gsan,consan"}

    assert is_enabled(options, "consan")
    assert not is_enabled(options, "proton")


def test_dynamic_instrumentation_and_dialect_loading():
    calls = []

    assert not instrument("context", point="load-dialects", backend="test")
    register_instrumentation(point="load-dialects", backend="test", callback=lambda context: calls.append(
        ("dialects", context)))
    register_instrumentation(point="ttgpuir-to-llvmir", backend="test", callback=lambda _pm: calls.append("passes"))
    try:
        assert instrument("context", point="load-dialects", backend="test")
        assert instrument("pm", point="ttgpuir-to-llvmir", backend="test", context="module-context")
        assert calls == [("dialects", "context"), ("dialects", "module-context"), "passes"]
    finally:
        unregister_instrumentation(point="load-dialects", backend="test")
        unregister_instrumentation(point="ttgpuir-to-llvmir", backend="test")

    assert not instrument("context", point="load-dialects", backend="test")


@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
@pytest.mark.parametrize("explicit_strides", [False, True])
def test_ppu_aiu_gluon_stride_binding(order, explicit_strides, tmp_path):
    from triton._C import libtriton
    if not hasattr(libtriton, "ppu"):
        pytest.skip("Requires the PPU compiler backend")
    from triton._C.libtriton import gluon_ir, ir, ppu
    from triton.experimental.gluon.language.ppu.ppu0015.aiu import get_default_layout

    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    layout, root = get_default_layout(1, [16, 16], 16, order=order)
    bases = str(layout.offset_bases)
    source = tmp_path / "aiu-binding.mlir"
    source.write_text(f'''
#linear = #ttg.shared_linear<{{offset = {bases}, block = []}}, alignment = 128>
#smem = #ttg.shared_memory
module {{
  tt.func private @copy(%ptr: !tt.ptr<f16>, %view: !ttg.memdesc<16x16xf16, #linear, #smem, mutable, {root[0]}x{root[1]}>) {{
    tt.return
  }}
}}
''')
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    blocks = []
    mod.walk(lambda op: blocks.append(op.get_block()) if op.get_name() == "tt.return" else None)
    block = blocks[0]
    builder = gluon_ir.GluonOpBuilder(context)
    builder.set_insertion_point_to_start(block)
    zero = builder.get_int32(0)
    shape = [builder.get_int64(48), builder.get_int64(80)]
    expected = [96, 1] if order == (1, 0) else [1, 64]
    strides = [builder.get_int64(value) for value in expected] if explicit_strides else None
    builder.create_async_aiu_copy_global_to_local(block.get_argument(1), block.get_argument(0), [zero, zero], shape,
                                                  strides)
    if not explicit_strides:
        expected = [80, 1] if order == (1, 0) else [1, 48]
    copies = []
    mod.walk(lambda op: copies.append(op) if op.get_name() == "ttpg.async_aiu_copy_global_to_local" else None)
    assert len(copies) == 1
    assert copies[0].get_num_operands() == 8
    constants = {}
    mod.walk(lambda op: constants.update({op.get_result(0).id(): op.get_constant_value()})
             if op.get_name() == "arith.constant" else None)
    assert [constants[copies[0].get_operand(i).id()] for i in (5, 6)] == expected


@pytest.fixture
def ppu_compiler(monkeypatch):
    from triton._C import libtriton
    if not hasattr(libtriton, "ppu"):
        pytest.skip("Requires the PPU compiler backend")
    from triton.backends.ppu import compiler

    # Exercise explicit compiler targets without requiring a PPU runtime/device.
    monkeypatch.setattr(compiler, "is_ppu_device", lambda: True)
    monkeypatch.setattr(compiler.knobs.runtime, "override_arch", None)
    return compiler


@pytest.mark.parametrize("reader_plan", [0, 1])
def test_ppu_bulk_reader_plan_layout_fold(reader_plan, ppu_compiler, tmp_path):
    from triton._C.libtriton import ir, passes, ppu

    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    source = tmp_path / "reader-fold.mlir"
    source.write_text(f'''
#src = #ttg.blocked<{{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}}>
#dst = #ttg.blocked<{{sizePerThread = [2, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [0, 1]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"}} {{
  tt.func @fold(%mem: !ttg.memdesc<32x32xf16, #shared, #smem, mutable>) -> tensor<32x32xf16, #dst> {{
    %load = ttg.local_load %mem {{ppu.bulk_reader_plan = {reader_plan} : i32}} : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #src>
    %converted = ttg.convert_layout %load : tensor<32x32xf16, #src> -> tensor<32x32xf16, #dst>
    tt.return %converted : tensor<32x32xf16, #dst>
  }}
}}
''')
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    pm = ir.pass_manager(context)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, "reader_layout_fold")
    text = str(mod)
    assert "ttg.convert_layout" not in text
    returned = next(line for line in text.splitlines() if "tt.return " in line).split("tt.return ")[1].split(" :")[0]
    load = next(line for line in text.splitlines() if f"{returned} = ttg.local_load " in line)
    assert f"ppu.bulk_reader_plan = {reader_plan} : i32" in load


@pytest.mark.parametrize("operand", [0, 1])
@pytest.mark.parametrize("alignment", [16, 128])
@pytest.mark.parametrize("reader_plan", [0, 1])
def test_ppu_reader_ordinary_swizzle_plan(operand, alignment, reader_plan, ppu_compiler, tmp_path):
    from triton._C.libtriton import ir, ppu

    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    source = tmp_path / "ordinary-reader.mlir"
    source.write_text(f'''
#mma = #ttg.ppu_mma<{{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 2}}>
#dot = #ttg.dot_op<{{opIdx = {operand}, parent = #mma, kWidth = 2}}>
#shared = #ttg.shared_linear<{{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 8], [2, 16], [4, 32], [8, 0], [16, 0], [32, 0], [64, 0]], block = []}}, alignment = {alignment}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"}} {{
  tt.func @read(%mem: !ttg.memdesc<128x128xf16, #shared, #smem, mutable>) -> tensor<128x128xf16, #dot> {{
    %values = ttg.local_load %mem : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #dot>
    tt.return %values : tensor<128x128xf16, #dot>
  }}
}}
''')
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    loads = []
    mod.walk(lambda op: loads.append(op) if op.get_name() == "ttg.local_load" else None)
    load = loads[0]
    info = ppu._inspect_shared_reader_plan(
        load.get_operand(0).get_type(),
        load.get_result(0).get_type(), 0, reader_plan)
    assert len(info) == 5
    assert info[0] in (64, 128)
    assert info[1] > 0
    assert info[2] > 0
    assert info[3] == 1
    assert info[4] == reader_plan
    assert ppu._inspect_shared_reader_plan(load.get_operand(0).get_type(), load.get_result(0).get_type(), 2, 0) == []


@pytest.mark.parametrize("alignment", [16, 128])
@pytest.mark.parametrize("reader_plan", [0, 1])
def test_ppu_reader_alignment_cost(alignment, reader_plan, ppu_compiler, tmp_path):
    from triton._C.libtriton import ir, ppu

    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    source = tmp_path / "reader-alignment.mlir"
    source.write_text(f'''
#mma = #ttg.ppu_mma<{{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}}>
#dot = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 2}}>
#shared = #ttg.shared_linear<{{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}}, alignment = {alignment}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"}} {{
  tt.func @read(%mem: !ttg.memdesc<16x32xf16, #shared, #smem, mutable>) -> tensor<16x32xf16, #dot> {{
    %values = ttg.local_load %mem : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> tensor<16x32xf16, #dot>
    tt.return %values : tensor<16x32xf16, #dot>
  }}
}}
''')
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    loads = []
    mod.walk(lambda op: loads.append(op) if op.get_name() == "ttg.local_load" else None)
    load = loads[0]
    info = ppu._inspect_shared_reader_plan(
        load.get_operand(0).get_type(),
        load.get_result(0).get_type(), 0, reader_plan)
    assert info[:4] == [64, 2, 0, 0]
    assert info[4] == (reader_plan == 1 or alignment == 128)


@pytest.mark.parametrize("reader_plan", [0, 1])
def test_ppu_reader_equivalent_encoding(reader_plan, ppu_compiler, tmp_path):
    from triton._C.libtriton import ir, ppu

    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    source = tmp_path / "equivalent-reader.mlir"
    source.write_text('''
#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#linear = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 16>
#swizzled = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  tt.func @linear(%mem: !ttg.memdesc<16x32xf16, #linear, #smem, mutable>) -> tensor<16x32xf16, #dot> {
    %values = ttg.local_load %mem : !ttg.memdesc<16x32xf16, #linear, #smem, mutable> -> tensor<16x32xf16, #dot>
    tt.return %values : tensor<16x32xf16, #dot>
  }
  tt.func @swizzled(%mem: !ttg.memdesc<16x32xf16, #swizzled, #smem, mutable>) -> tensor<16x32xf16, #dot> {
    %values = ttg.local_load %mem : !ttg.memdesc<16x32xf16, #swizzled, #smem, mutable> -> tensor<16x32xf16, #dot>
    tt.return %values : tensor<16x32xf16, #dot>
  }
}
''')
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    loads = []
    mod.walk(lambda op: loads.append(op) if op.get_name() == "ttg.local_load" else None)
    infos = [
        ppu._inspect_shared_reader_plan(op.get_operand(0).get_type(),
                                        op.get_result(0).get_type(), 0, reader_plan) for op in loads
    ]
    assert infos == [[64, 2, 0, 0, reader_plan]] * 2


@pytest.mark.parametrize("reader_plan", [0, 1])
def test_ppu_reader_equivalent_target(reader_plan, ppu_compiler, tmp_path):
    from triton._C.libtriton import ir, ppu

    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    source = tmp_path / "equivalent-target.mlir"
    source.write_text('''
#mma = #ttg.ppu_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 16], vecSize = 2}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#registers = #ttg.linear<{register = [[0, 1], [8, 0], [0, 8], [0, 16]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [], block = []}>
#shared = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 8], [4, 16], [8, 0]], block = []}, alignment = 128>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:89"} {
  tt.func @dot(%mem: !ttg.memdesc<16x32xf16, #shared, #smem, mutable>) -> tensor<16x32xf16, #dot> {
    %values = ttg.local_load %mem : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> tensor<16x32xf16, #dot>
    tt.return %values : tensor<16x32xf16, #dot>
  }
  tt.func @registers(%mem: !ttg.memdesc<16x32xf16, #shared, #smem, mutable>) -> tensor<16x32xf16, #registers> {
    %values = ttg.local_load %mem : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> -> tensor<16x32xf16, #registers>
    tt.return %values : tensor<16x32xf16, #registers>
  }
}
''')
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    loads = []
    mod.walk(lambda op: loads.append(op) if op.get_name() == "ttg.local_load" else None)
    infos = [
        ppu._inspect_shared_reader_plan(op.get_operand(0).get_type(),
                                        op.get_result(0).get_type(), 0, reader_plan) for op in loads
    ]
    assert infos == [[64, 2, 0, 0, 1]] * 2


@pytest.mark.parametrize("capability", [80, 89])
def test_ppu_bulk_reader_plan_parse(capability, ppu_compiler):
    from triton.backends.compiler import GPUTarget

    backend = ppu_compiler.PPUBackend(GPUTarget("cuda", capability, 32))
    default = backend.parse_options({})
    assert default.arch == f"sm{capability}"
    assert type(default.ppu_bulk_reader_plan) is int
    assert default.ppu_bulk_reader_plan == 0
    assert backend.parse_options({"ppu_bulk_reader_plan": 0}) == default
    assert ppu_compiler.HGGCOptions().ppu_bulk_reader_plan == 0

    if capability == 89:
        assert backend.parse_options({"ppu_bulk_reader_plan": 1}).ppu_bulk_reader_plan == 1
    else:
        with pytest.raises(ValueError, match=r"requires sm89 \(PPU0015\)"):
            backend.parse_options({"ppu_bulk_reader_plan": 1})

    # The parsed architecture, including overrides, determines eligibility.
    assert backend.parse_options({"arch": "sm89", "ppu_bulk_reader_plan": 1}).ppu_bulk_reader_plan == 1
    with pytest.raises(ValueError, match=r"requires sm89 \(PPU0015\)"):
        backend.parse_options({"arch": "sm80", "ppu_bulk_reader_plan": 1})
    with pytest.raises(ValueError, match=r"requires sm89 \(PPU0015\)"):
        ppu_compiler.HGGCOptions(arch="sm80", ppu_bulk_reader_plan=1)


@pytest.mark.parametrize("capability", [80, 89])
def test_ppu_bulk_reader_plan_hash(capability, ppu_compiler):
    from triton.backends.compiler import GPUTarget

    backend = ppu_compiler.PPUBackend(GPUTarget("cuda", capability, 32))
    # Use this existing file so hashing does not depend on an installed libdevice.
    opts = {"extern_libs": {"libdevice": __file__}}
    default = backend.parse_options(opts)
    zero = backend.parse_options({**opts, "ppu_bulk_reader_plan": 0})
    assert default.hash() == zero.hash()
    if capability == 89:
        one = backend.parse_options({**opts, "ppu_bulk_reader_plan": 1})
        assert one.hash() != zero.hash()


@pytest.mark.parametrize("capability", [80, 89])
@pytest.mark.parametrize("value", [
    -1,
    2,
    True,
    False,
    0.0,
    1.0,
    "0",
    "1",
    None,
    pytest.param(type("IntSubclass", (int, ), {})(1), id="int-subclass"),
])
def test_ppu_bulk_reader_plan_bad_value(capability, value, ppu_compiler):
    from triton.backends.compiler import GPUTarget

    backend = ppu_compiler.PPUBackend(GPUTarget("cuda", capability, 32))
    with pytest.raises(ValueError, match="ppu_bulk_reader_plan must be an integer equal to 0 or 1"):
        backend.parse_options({"ppu_bulk_reader_plan": value})
    with pytest.raises(ValueError, match="ppu_bulk_reader_plan must be an integer equal to 0 or 1"):
        ppu_compiler.HGGCOptions(arch=f"sm{capability}", ppu_bulk_reader_plan=value)


@pytest.mark.parametrize("capability", [80, 89])
def test_ppu_bulk_reader_plan_binding(capability, ppu_compiler):
    context = ppu_compiler.ir.context()
    default_pm = ppu_compiler.ir.pass_manager(context)
    zero_pm = ppu_compiler.ir.pass_manager(context)
    add_to_llvmir = ppu_compiler.ppu.passes.ttgpuir.add_to_llvmir
    add_to_llvmir(default_pm, capability, False)
    add_to_llvmir(zero_pm, capability, False, 0)
    assert default_pm.get_pipeline_str() == zero_pm.get_pipeline_str()
    if capability == 89:
        one_pm = ppu_compiler.ir.pass_manager(context)
        add_to_llvmir(one_pm, capability, False, 1)
        assert one_pm.get_pipeline_str() != zero_pm.get_pipeline_str()


@pytest.mark.parametrize("capability, bulk_reader_plan", [(80, 0), (89, 0), (89, 1)])
def test_ppu_proton_shared_buffer_before_llvm(capability, bulk_reader_plan, ppu_compiler, monkeypatch, tmp_path):
    from triton._C.libtriton import ir, passes, ppu, proton
    from triton.backends.compiler import GPUTarget

    backend = ppu_compiler.PPUBackend(GPUTarget("cuda", capability, 32))
    options = backend.parse_options({"ppu_bulk_reader_plan": 1} if bulk_reader_plan else {})
    assert options.ppu_bulk_reader_plan == bulk_reader_plan
    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    proton.load_dialects(context)
    source = tmp_path / "proton.ttgir"
    source.write_text('''
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "ppu:CAPABILITY"} {
  tt.func @profiled() {
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    proton.record start "scope"
    proton.record end "scope"
    ttg.local_dealloc %buffer : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return
  }
}
'''.replace("CAPABILITY", str(capability)))
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context
    if capability == 89:
        pm = ir.pass_manager(context)
        ppu.passes.ttgpuir.add_canonicalize_shared_layouts(pm)
        pm.run(mod, "early_shared_canonicalization")

    instrumentation_pipeline = None

    def add_proton_passes(pm):
        nonlocal instrumentation_pipeline
        proton.add_convert_proton_to_protongpu(pm, proton.METRIC_TYPE.CYCLE, proton.SAMPLING_STRATEGY.NONE, "",
                                               proton.GRANULARITY.WARP, proton.BUFFER_STRATEGY.CIRCULAR,
                                               proton.BUFFER_TYPE.SHARED, 1024, 32768, 1, 128, True)
        passes.common.add_cse(pm)
        proton.add_allocate_proton_shared_memory(pm)
        instrumentation_pipeline = pm.get_pipeline_str()

    class BeforeLLVM(Exception):
        pass

    def check_before_llvm(pm, compute_capability, is_fpsan, ppu_bulk_reader_plan):
        assert compute_capability == capability
        assert not is_fpsan
        assert ppu_bulk_reader_plan == bulk_reader_plan
        canonicalize = "tritonppugpu-canonicalize-shared-layouts"
        expected_pipeline = instrumentation_pipeline
        assert canonicalize not in expected_pipeline
        assert expected_pipeline.index("allocate-shared-memory-ppu") < expected_pipeline.index(
            "tritongpu-global-scratch-memory-allocation") < expected_pipeline.index("convert-proton-to-protongpu")
        if capability == 89:
            expected_pipeline = expected_pipeline[:-1] + "," + canonicalize + ")"
        assert pm.get_pipeline_str() == expected_pipeline
        pm.run(mod, "proton_before_llvm")
        assembly = str(mod)
        buffer = next(line for line in assembly.splitlines()
                      if "ttg.local_alloc" in line and "memdesc<256x1xi32," in line)
        encoding = buffer.split("memdesc<256x1xi32, ")[1].split(",")[0]
        layout = next(line for line in assembly.splitlines() if line.startswith(encoding + " = "))
        if capability == 89:
            assert "#ttg.shared_linear<" in layout
            assert "alignment = 16" in layout
        else:
            assert "#ttg.swizzled_shared<" in layout
        assert "allocation.offset = 16 : i32" in buffer
        assert mod.get_int_attr("ttg.shared") == 1040
        assert "proton_gpu.segment_alloc" in assembly
        assert "<1024, #smem, warp>" in assembly
        raise BeforeLLVM

    monkeypatch.setattr(ppu.passes.ttgpuir, "add_to_llvmir", check_before_llvm)
    register_instrumentation(point="ttgpuir-to-llvmir", backend="ppu", callback=add_proton_passes)
    try:
        with pytest.raises(BeforeLLVM):
            backend.make_llir(mod, {}, options, capability)
    finally:
        unregister_instrumentation(point="ttgpuir-to-llvmir", backend="ppu")


@pytest.mark.skipif(not (is_cuda() or is_ppu()), reason="only currently tested on CUDA or PPU")
def test_inspection(monkeypatch, fresh_knobs, tmp_path: pathlib.Path):
    stage_name = 'make_ttgir'
    curr_repro_path = tmp_path / ("repro_prefix." + stage_name + ".repro.mlir")
    repro_path = tmp_path / "repro_prefix"

    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(repro_path))

    inspect_stages_hook_called = False
    make_ttgir_wrapper_called = False

    def get_key():
        return pathlib.Path(__file__).read_text()

    def get_hash():
        return hashlib.sha256(get_key().encode('utf-8')).hexdigest()

    def inspect_stages_hook(self=None, stages=None, options=None, language=None, capability=None):
        if all(arg is None for arg in (stages, options, language, capability)):
            return get_key(), get_hash()
        nonlocal inspect_stages_hook_called
        inspect_stages_hook_called = True

        def make_ttgir_wrapper(src, metadata, options, capability):
            nonlocal make_ttgir_wrapper_called
            make_ttgir_wrapper_called = True
            return self.make_ttgir(src, metadata, options, capability)

        stages["ttgir"] = lambda src, metadata: make_ttgir_wrapper(src, metadata, options, capability)

    @triton.jit
    def k1():
        return

    @triton.jit
    def k2():
        return

    # Run once to get the clean/golden repro dump
    k1[(1, )]()
    assert not inspect_stages_hook_called and not make_ttgir_wrapper_called
    assert os.path.exists(curr_repro_path)
    golden_repro = curr_repro_path.read_text()
    curr_repro_path.unlink()

    # Setup hook and call again, check if hooks got called
    fresh_knobs.runtime.add_stages_inspection_hook = inspect_stages_hook
    k2[(1, )]()
    assert inspect_stages_hook_called and make_ttgir_wrapper_called
    assert os.path.exists(curr_repro_path)
    hook_repro = curr_repro_path.read_text()

    # Check that repros match
    assert golden_repro.replace('k1', 'dummy') == hook_repro.replace('k2', 'dummy')
