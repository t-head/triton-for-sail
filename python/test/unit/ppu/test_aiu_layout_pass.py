import pytest

from triton._C import libtriton

if not hasattr(libtriton, "ppu"):
    pytest.skip("Requires the PPU backend", allow_module_level=True)

from triton._C.libtriton import ir, ppu
from triton.backends.ppu.aiu_planner import planner_options


def module(tmp_path, target=89, cols=128, uses=1, order="1, 0", num_loads=1):
    ctx = ir.context()
    ir.load_dialects(ctx)
    ppu.load_dialects(ctx)
    path = tmp_path / "plan.ttgir"
    args = ", ".join(f"%p{i}: !tt.ptr<f16>" for i in range(num_loads))
    ops = []
    for i in range(num_loads):
        ops.append(f"%x{i} = tt.aiu_load %p{i}[%i, %i] [%s, %s] [%s, %one] [[{order}]] : "
                   f"!tt.ptr<f16> -> tensor<64x{cols}xf16, #blocked>")
        for j in range(uses):
            ops.append(f"%y{i}_{j} = ttg.convert_layout %x{i} : tensor<64x{cols}xf16, #blocked> "
                       f"-> tensor<64x{cols}xf16, #dot>")
    body = "\n    ".join(ops)
    path.write_text(f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}}>
#mma = #ttg.ppu_mma<{{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 2}}>
#dot = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 2}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   ttg.target = "ppu:{target}", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func @test({args}) {{
    %i = arith.constant 0 : i32
    %s = arith.constant 128 : i64
    %one = arith.constant 1 : i64
    {body}
    tt.return
  }}
}}
""")
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    loads = []
    mod.walk(lambda op: loads.append(op) if op.get_name() == "tt.aiu_load" else None)
    return mod, loads[0]


def run(mod, reader=0, strategy="single", stages=3):
    pm = ir.pass_manager(mod.context)
    ppu.passes.ttppugpuir.add_plan_aiu_layouts(pm, reader, strategy, stages)
    pm.run(mod, "plan-aiu")


@pytest.mark.parametrize("reader", [0, 1])
@pytest.mark.parametrize("order", ["1, 0", "0, 1"])
def test_rank_and_pass(tmp_path, reader, order):
    mod, load = module(tmp_path, order=order)
    ranked = ppu.rank_aiu_writers(load, reader)
    assert ranked and sum(w["default"] for w in ranked) == 1
    assert "ppu.aiu_plan" not in str(mod)
    scores = [w["write_cost"] + w["read_cost"] for w in ranked]
    assert scores == sorted(scores)
    assert len({w["read_cost"] for w in ranked}) >= 2
    for layout in {w["layout"] for w in ranked}:
        assert len({w["read_cost"] for w in ranked if w["layout"] == layout}) == 1
    best = ranked[0]
    assert not best["default"]
    run(mod, reader)
    first = str(mod)
    assert f'ppu.aiu_plan = {best["code"]} : i32' in first
    run(mod, reader)
    assert str(mod) == first


@pytest.mark.parametrize("kwargs", [dict(target=80), dict(cols=16), dict(uses=0), dict(uses=2)])
def test_fallback(tmp_path, kwargs):
    mod, load = module(tmp_path, **kwargs)
    assert not ppu.rank_aiu_writers(load, 0)
    before = str(mod)
    run(mod)
    assert str(mod) == before


def test_manual_wins(tmp_path):
    mod, load = module(tmp_path)
    builder = ir.builder(mod.context)
    load.get_result(0).set_attr("ppu.aiu_plan", builder.get_int32_attr((128 << 16) | (1 << 8) | 2))
    before = str(mod)
    run(mod)
    assert str(mod) == before


@pytest.mark.parametrize("strategy,cols", [("single", 128), ("writer", 64), ("joint", 128)])
@pytest.mark.parametrize("manual", [None, 0, 1])
def test_two_loads_idempotent(tmp_path, strategy, cols, manual):
    mod, _ = module(tmp_path, cols=cols, num_loads=2)
    if manual is not None:
        loads = []
        mod.walk(lambda op: loads.append(op) if op.get_name() == "tt.aiu_load" else None)
        builder = ir.builder(mod.context)
        code = (128 << 16) | (1 << 8) | 2
        loads[manual].get_result(0).set_attr("ppu.aiu_plan", builder.get_int32_attr(code))
    before = str(mod)
    run(mod, strategy=strategy)
    first = str(mod)
    assert first.count("ppu.aiu_plan") == (2 if strategy == "joint" else 1)
    if manual is not None:
        assert f"ppu.aiu_plan = {code} : i32" in first
        if strategy != "joint":
            assert first == before
    run(mod, strategy=strategy)
    assert str(mod) == first


def test_budget():
    assert list(planner_options()) == [{},
                                       dict(aiu_layout_policy="planner"),
                                       dict(aiu_layout_policy="planner_writer"),
                                       dict(aiu_layout_policy="planner_joint")]


def test_pressure_ignores_plain_load(tmp_path):
    mod, load = module(tmp_path)
    assert ppu.rank_aiu_writers(load, 0)
    before = str(mod)
    run(mod, strategy="pressure")
    assert str(mod) == before


def test_same_layout_writer(tmp_path):
    mod, load = module(tmp_path, cols=64)
    ranked = ppu.rank_aiu_writers(load, 0)
    base = next(r for r in ranked if r["default"])
    other = next(r for r in ranked if not r["default"] and r["layout"] == base["layout"])
    run(mod, strategy="writer")
    assert f'ppu.aiu_plan = {other["code"]} : i32' in str(mod)


@pytest.mark.parametrize("reordered, vector, stages, reader, count", [
    ("", 8, 3, 0, 1),
    ("", 8, 1, 0, 1),
    ("", 8, 2, 0, 0),
    ("", 8, 4, 0, 0),
    ("", 1, 3, 0, 0),
    ("", 8, 3, 1, 0),
    ("ab", 8, 2, 0, 2),
    ("ab", 8, 3, 0, 2),
    ("ab", 8, 2, 1, 0),
    ("a", 8, 3, 0, 0),
    ("b", 8, 3, 0, 0),
])
def test_pressure_scales(tmp_path, reordered, vector, stages, reader, count):
    ctx = ir.context()
    ir.load_dialects(ctx)
    ppu.load_dialects(ctx)
    path = tmp_path / "scaled.ttgir"

    def scale(operand):
        if operand not in reordered:
            return f"%s{operand} = tt.load %scale{operand} : tensor<128x8x!tt.ptr<i8>, #s>"
        return f"""
    %raw{operand} = tt.load %scale{operand} : tensor<128x8x!tt.ptr<i8>, #s>
    %u{operand} = tt.reshape %raw{operand} : tensor<128x8xi8, #s> -> tensor<1x2x32x4x4xi8, #unpack>
    %t{operand} = tt.trans %u{operand} {{order = array<i32: 0, 3, 2, 1, 4>}} :
        tensor<1x2x32x4x4xi8, #unpack> -> tensor<1x4x32x2x4xi8, #perm>
    %r{operand} = tt.reshape %t{operand} : tensor<1x4x32x2x4xi8, #perm> -> tensor<128x8xi8, #linear>
    %s{operand} = ttg.convert_layout %r{operand} : tensor<128x8xi8, #linear> -> tensor<128x8xi8, #s>
    """

    path.write_text(f"""
#a = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}}>
#b = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}}>
#s = #ttg.blocked<{{sizePerThread = [1, {vector}], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}}>
#mma = #ttg.ppu_mma<{{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 2}}>
#unpack = #ttg.blocked<{{sizePerThread = [1, 1, 1, 2, 4], threadsPerWarp = [1, 1, 16, 2, 1],
                        warpsPerCTA = [1, 2, 2, 1, 1], order = [4, 3, 2, 1, 0]}}>
#perm = #ttg.blocked<{{sizePerThread = [1, 2, 1, 1, 4], threadsPerWarp = [1, 2, 16, 1, 1],
                      warpsPerCTA = [1, 1, 2, 2, 1], order = [4, 1, 2, 3, 0]}}>
#linear = #ttg.linear<{{register = [[0, 1], [0, 2], [32, 0]], lane = [[64, 0], [1, 0], [2, 0], [4, 0], [8, 0]],
                       warp = [[16, 0], [0, 4]], block = []}}>
#da = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 4}}>
#db = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 4}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   ttg.target = "ppu:89", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func @scaled(%p: !tt.ptr<i8>, %q: !tt.ptr<i8>, %scalea: tensor<128x8x!tt.ptr<i8>, #s>,
                  %scaleb: tensor<128x8x!tt.ptr<i8>, #s>,
                  %acc: tensor<128x128xf32, #mma>) {{
    %i = arith.constant 0 : i32
    %n = arith.constant 128 : i64
    %one = arith.constant 1 : i64
    %a = tt.aiu_load %p[%i, %i] [%n, %n] [%n, %one] [[1, 0]] : !tt.ptr<i8> -> tensor<128x128xi8, #a>
    %b = tt.aiu_load %q[%i, %i] [%n, %n] [%one, %n] [[0, 1]] : !tt.ptr<i8> -> tensor<128x128xi8, #b>
    %da = ttg.convert_layout %a : tensor<128x128xi8, #a> -> tensor<128x128xi8, #da>
    %db = ttg.convert_layout %b : tensor<128x128xi8, #b> -> tensor<128x128xi8, #db>
    {scale("a")}
    {scale("b")}
    %r = tt.dot_scaled %da scale %sa, %db scale %sb, %acc lhs = e2m1 rhs = e2m1 {{fastMath = false}} :
         tensor<128x128xi8, #da>, tensor<128x8xi8, #s> * tensor<128x128xi8, #db>, tensor<128x8xi8, #s>
         -> tensor<128x128xf32, #mma>
    tt.return
  }}
}}
""")
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    run(mod, reader, "pressure", stages)
    loads = [line for line in str(mod).splitlines() if "tt.aiu_load" in line]
    assert len(loads) == 2
    for i, load in enumerate(loads):
        if i < count:
            assert f'ppu.aiu_plan = {(64 << 16) | (1 << 8) | 4} : i32' in load
        else:
            assert "ppu.aiu_plan" not in load
    before = str(mod)
    run(mod, reader, "pressure", stages)
    assert str(mod) == before
