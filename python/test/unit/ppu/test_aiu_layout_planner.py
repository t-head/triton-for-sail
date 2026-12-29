import pytest

from triton._C import libtriton

if not hasattr(libtriton, "ppu"):
    pytest.skip("Requires the PPU backend", allow_module_level=True)

from triton._C.libtriton import ir, ppu
from triton.backends.ppu import aiu_planner, compiler
from triton.backends.compiler import GPUTarget


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
@pytest.mark.parametrize("warps", [1, 2, 4, 8])
def test_enumerate(bits, order, warps):
    shape = [64, 128] if order[0] else [128, 64]
    groups = aiu_planner.enumerate_layouts(shape, bits, order, warps)
    writers = [w for g in groups for w in g]
    assert len({w.layout for w in writers}) == len(groups)
    assert all(len({w.layout for w in group}) == 1 for group in groups)
    assert sum(w.default for w in writers) == 1
    assert len({w.code for w in writers}) == len(writers)
    assert len(writers) > 0
    assert groups[0][0].cost == min(w.cost for w in writers)
    for w in writers:
        width, wc, ww = map(int, w.spec.split("x"))
        assert w.active_warps == wc * ww <= warps
        assert 64 // ww >= 16
        assert w.copy_rounds * width * wc == 128 * bits // 8


def test_mapping_identity():
    groups = aiu_planner.enumerate_layouts([128, 128], 8, [1, 0], 4)
    ids = {w.spec: w.layout for group in groups for w in group}
    assert ids["64x1x4"] == ids["64x2x1"] == ids["64x1x2"]
    assert ids["64x1x4"] != ids["64x2x2"]
    assert ids["64x1x4"] != ids["128x1x4"]
    narrow = aiu_planner.enumerate_layouts([64, 16], 16, [1, 0], 4)
    assert len(narrow) == len(narrow[0]) == 1
    assert narrow[0][0].default


@pytest.mark.parametrize("shape,bits,order,warps", [
    ([64, 64], 4, [1, 0], 4),
    ([8, 64], 16, [1, 0], 4),
    ([64, 48], 16, [1, 0], 4),
    ([64, 64], 16, [0, 0], 4),
    ([64, 64], 16, [1, 0], 0),
    ([64, 64], 16, [1, 0], 3),
    ([64, 64], 16, [1, 0], 64),
    ([64], 16, [1, 0], 4),
    ([65536, 65536], 16, [1, 0], 4),
])
def test_invalid_domain(shape, bits, order, warps):
    assert not aiu_planner.enumerate_layouts(shape, bits, order, warps)


def test_tuning_plans():
    operands = [((32, 64), 16, (1, 0)), ((128, 64), 16, (0, 1))]
    plans = list(aiu_planner.tuning_plans(operands, 4))
    full = list(aiu_planner.tuning_plans(operands, 4, full=True))
    assert plans[0] == full[0] == ""
    assert "64x2x2,128x1x4" in plans
    assert len(set(plans)) == len(plans)
    assert set(plans) < set(full)
    count = sum(len(group) for op in operands for group in aiu_planner.enumerate_layouts(*op, 4))
    assert len(set(full)) == len(full) == count - len(operands) + 2
    assert list(aiu_planner.tuning_plans([((64, 16), 16, (1, 0))], 4)) == [""]


def test_options(monkeypatch):
    monkeypatch.setattr(compiler, "is_ppu_device", lambda: True)
    monkeypatch.setattr(compiler.knobs.runtime, "override_arch", None)
    for capability in (80, 89, 90):
        backend = compiler.PPUBackend(GPUTarget("cuda", capability, 32))
        assert backend.parse_options({}).aiu_layout_policy == "default"
        if capability != 89:
            with pytest.raises(ValueError, match="PPU0015"):
                backend.parse_options(dict(aiu_layout_policy="auto"))
            with pytest.raises(ValueError, match="PPU0015"):
                backend.parse_options(dict(aiu_layout_policy="planner"))
            with pytest.raises(ValueError, match="PPU0015"):
                backend.parse_options(dict(aiu_layout_policy="static"))
            continue
        with pytest.raises(ValueError, match="aiu_layout_policy"):
            backend.parse_options(dict(aiu_layout_policy="bad"))
        for reader in (-1, 2, 1.0, "1"):
            with pytest.raises(ValueError, match="bulk_reader_plan"):
                backend.parse_options(dict(bulk_reader_plan=reader))
        opts = [{},
                dict(aiu_layout_policy="auto"),
                dict(aiu_layout_policy="planner"),
                dict(aiu_layout_policy="static"),
                dict(aiu_plans="default,auto"),
                dict(bulk_reader_plan=1)]
        assert len({backend.parse_options(o).hash() for o in opts}) == len(opts)


def test_manual_validation_and_precedence(tmp_path):
    context = ir.context()
    ir.load_dialects(context)
    ppu.load_dialects(context)
    source = tmp_path / "loads.ttir"
    source.write_text("""
module {
  tt.func @test(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>) {
    %i = arith.constant 0 : i32
    %s = arith.constant 128 : i64
    %one = arith.constant 1 : i64
    %x = tt.aiu_load %a[%i, %i] [%s, %s] [%s, %one] [[1, 0]] : !tt.ptr<f16> -> tensor<64x128xf16>
    %y = tt.aiu_load %b[%i, %i] [%s, %s] [%one, %s] [[0, 1]] : !tt.ptr<f16> -> tensor<128x64xf16>
    tt.return
  }
}
""")
    mod = ir.parse_mlir_module(str(source), context)
    mod.context = context

    def apply(spec):
        aiu_planner.apply_plans(mod, compiler.HGGCOptions(arch="sm89", aiu_plans=spec, aiu_layout_policy="auto"))

    for spec in ("auto,64x8x1", "64x1x4,128x1x8", "auto,bad", "default"):
        with pytest.raises(ValueError):
            apply(spec)
        assert "ppu.aiu_plan" not in str(mod)
    apply("default,auto")
    assert str(mod).count("ppu.aiu_plan") == 1
    assert f"ppu.aiu_plan = {(128 << 16) | (1 << 8) | 4} : i32" in str(mod)
