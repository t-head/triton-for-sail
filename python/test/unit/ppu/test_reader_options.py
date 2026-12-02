"""CPU-only reader option and cache-key tests; no device discovery or compilation."""

import inspect
from types import MethodType, SimpleNamespace

import pytest

from triton._C.libtriton import get_cache_invalidating_env_vars
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.backends.ppu import compiler as ppu_compiler
from triton.backends.ppu.compiler import HGGCOptions, PPUBackend
from triton.runtime.jit import JITFunction, KernelParam, compute_cache_key, create_function_from_signature

READER_ENV = "TRITON_PPU_ENABLE_TIX_LDMATRIX_SWZL"
READER_OPTION = "enable_tix_ldmatrix_swzl"


@pytest.fixture(autouse=True)
def reader_knobs(fresh_knobs):
    return fresh_knobs


@pytest.fixture
def make_backend(monkeypatch):
    # BaseBackend.__init__ checks supports_target, which otherwise discovers devices.
    monkeypatch.setattr(PPUBackend, "supports_target", staticmethod(lambda target: target.backend == "cuda"))
    return lambda capability: PPUBackend(GPUTarget("cuda", capability, 32))


@pytest.fixture
def mock_libdevice_hash(monkeypatch):
    # HGGCOptions adds libdevice even when extern_libs={}, so do not open a native library.
    monkeypatch.setattr(ppu_compiler, "file_hash", lambda path: "cpu-test-libdevice-hash")


@pytest.fixture
def cpu_binder(make_backend):
    backend = make_backend(89)
    signature = inspect.Signature([inspect.Parameter("value", inspect.Parameter.POSITIONAL_OR_KEYWORD)])
    params = [KernelParam(0, signature.parameters["value"], False, False)]
    binder = create_function_from_signature(signature, params, backend)
    return backend, binder, params


def test_hggc_options_keep_stable_dataclass_defaults():
    options = HGGCOptions()
    assert options.enable_tix_ldmatrix_swzl is False
    assert options.swzl_bulk_reader == 0


@pytest.mark.parametrize("env_value,expected", [(None, None), ("0", False), ("1", True)])
def test_reader_knob_is_optional_boolean(env_value, expected, monkeypatch, reader_knobs):
    descriptor = reader_knobs.ppu.knob_descriptors[READER_OPTION]
    assert isinstance(descriptor, reader_knobs.env_opt_bool)
    assert descriptor.key == READER_ENV
    if env_value is None:
        monkeypatch.delenv(READER_ENV, raising=False)
    else:
        monkeypatch.setenv(READER_ENV, env_value)
    assert reader_knobs.ppu.enable_tix_ldmatrix_swzl is expected


@pytest.mark.parametrize("capability,expected", [(89, True), (80, False), (86, False), (90, False)])
@pytest.mark.parametrize("raw", [{}, {READER_OPTION: None}], ids=["absent", "explicit-none"])
def test_reader_default_is_only_ppu0015(capability, expected, raw, make_backend):
    backend = make_backend(capability)
    resolved = backend.get_cache_key_options(raw)
    parsed = backend.parse_options(raw)
    assert resolved["arch"] == parsed.arch == f"sm{capability}"
    assert resolved[READER_OPTION] is expected
    assert parsed.enable_tix_ldmatrix_swzl is expected
    assert parsed.swzl_bulk_reader == 0


@pytest.mark.parametrize("capability", [80, 86, 89, 90])
@pytest.mark.parametrize("env_value,expected", [("0", False), ("1", True)])
@pytest.mark.parametrize("raw", [{}, {READER_OPTION: None}], ids=["absent", "explicit-none"])
def test_environment_overrides_architecture_default(capability, env_value, expected, raw, monkeypatch, make_backend):
    monkeypatch.setenv(READER_ENV, env_value)
    backend = make_backend(capability)
    resolved = backend.get_cache_key_options(raw)
    assert resolved[READER_OPTION] is expected
    assert backend.parse_options(raw).enable_tix_ldmatrix_swzl is expected
    assert backend.parse_options(resolved).enable_tix_ldmatrix_swzl is expected


@pytest.mark.parametrize("capability", [80, 89])
@pytest.mark.parametrize("env_value,explicit", [("1", False), ("0", True)])
def test_explicit_reader_boolean_wins_over_environment(capability, env_value, explicit, monkeypatch, make_backend):
    monkeypatch.setenv(READER_ENV, env_value)
    backend = make_backend(capability)
    raw = {READER_OPTION: explicit}
    resolved = backend.get_cache_key_options(raw)
    assert resolved[READER_OPTION] is explicit
    assert backend.parse_options(raw).enable_tix_ldmatrix_swzl is explicit
    assert backend.parse_options(resolved).enable_tix_ldmatrix_swzl is explicit


@pytest.mark.parametrize("capability,override_arch,explicit_arch,expected_arch,expected", [
    (80, "sm89", None, "sm89", True),
    (89, "sm80", None, "sm80", False),
    (89, "sm86", None, "sm86", False),
    (89, "sm90", None, "sm90", False),
    (80, "sm89", "sm80", "sm80", False),
    (89, "sm80", "sm89", "sm89", True),
    (89, None, "sm90", "sm90", False),
    (80, None, "sm89", "sm89", True),
])
def test_reader_default_uses_resolved_architecture(capability, override_arch, explicit_arch, expected_arch, expected,
                                                   reader_knobs, make_backend):
    reader_knobs.runtime.override_arch = override_arch
    backend = make_backend(capability)
    raw = {"arch": explicit_arch, READER_OPTION: None}
    resolved = backend.get_cache_key_options(raw)
    parsed = backend.parse_options(raw)
    assert resolved["arch"] == parsed.arch == expected_arch
    assert resolved[READER_OPTION] is expected
    assert parsed.enable_tix_ldmatrix_swzl is expected


@pytest.mark.parametrize("ordinal", range(7))
@pytest.mark.parametrize("explicit", [None, False, True], ids=["default", "disabled", "enabled"])
def test_all_swzl_bulk_reader_tunings_are_retained(ordinal, explicit, make_backend):
    backend = make_backend(89)
    raw = {READER_OPTION: explicit, "swzl_bulk_reader": ordinal}
    resolved = backend.get_cache_key_options(raw)
    parsed = backend.parse_options(raw)
    assert resolved["swzl_bulk_reader"] == ordinal
    assert parsed.swzl_bulk_reader == ordinal
    assert HGGCOptions(swzl_bulk_reader=ordinal).swzl_bulk_reader == ordinal
    assert parsed.enable_tix_ldmatrix_swzl is (True if explicit is None else explicit)


@pytest.mark.parametrize("ordinal", [-1, 7])
def test_swzl_bulk_reader_rejects_out_of_range_ordinals(ordinal, make_backend):
    with pytest.raises(AssertionError, match="swzl_bulk_reader must be between 0 and 6"):
        HGGCOptions(swzl_bulk_reader=ordinal)
    with pytest.raises(AssertionError, match="swzl_bulk_reader must be between 0 and 6"):
        make_backend(89).parse_options({"swzl_bulk_reader": ordinal})


@pytest.mark.parametrize("raw", [
    {},
    {READER_OPTION: None, "swzl_bulk_reader": 6},
    {READER_OPTION: False, "arch": "sm80", "num_warps": 8},
    {"debug": False, "instrumentation_mode": "consan"},
])
def test_option_resolution_does_not_mutate_input(raw, make_backend):
    backend = make_backend(89)
    original = dict(raw)
    resolved = backend.get_cache_key_options(raw)
    assert resolved is not raw
    assert raw == original
    for key, value in original.items():
        if key not in ("arch", READER_OPTION):
            assert resolved[key] == value
    backend.parse_options(raw)
    assert raw == original
    resolved_original = dict(resolved)
    backend.parse_options(resolved)
    assert resolved == resolved_original


def test_reader_boolean_changes_options_hash(make_backend, mock_libdevice_hash):
    assert HGGCOptions().hash() == HGGCOptions(enable_tix_ldmatrix_swzl=False).hash()
    assert HGGCOptions(enable_tix_ldmatrix_swzl=False).hash() != HGGCOptions(enable_tix_ldmatrix_swzl=True).hash()
    backend = make_backend(89)
    implicit = backend.parse_options({})
    explicit_on = backend.parse_options({READER_OPTION: True})
    explicit_off = backend.parse_options({READER_OPTION: False})
    assert implicit.hash() == explicit_on.hash()
    assert implicit.hash() != explicit_off.hash()


@pytest.mark.parametrize("enabled", [False, True])
def test_bulk_reader_tunings_have_distinct_options_hashes(enabled, mock_libdevice_hash):
    implicit_zero = HGGCOptions(enable_tix_ldmatrix_swzl=enabled)
    explicit_zero = HGGCOptions(enable_tix_ldmatrix_swzl=enabled, swzl_bulk_reader=0)
    assert implicit_zero.hash() == explicit_zero.hash()
    hashes = {HGGCOptions(enable_tix_ldmatrix_swzl=enabled, swzl_bulk_reader=ordinal).hash() for ordinal in range(7)}
    assert len(hashes) == 7


def test_jit_cache_key_changes_when_reader_environment_changes(monkeypatch, cpu_binder):
    backend, binder, _ = cpu_binder
    raw = {"swzl_bulk_reader": 0}
    bound_args, specialization, options = binder(16, **raw)
    assert bound_args == {"value": 16}
    assert options == raw
    kernel_key_cache = {}
    keys = {}
    for env_value, expected in [("0", False), ("1", True)]:
        monkeypatch.setenv(READER_ENV, env_value)
        resolved = backend.get_cache_key_options(options)
        assert resolved[READER_OPTION] is expected
        assert backend.parse_options(resolved).enable_tix_ldmatrix_swzl is expected
        keys[expected] = compute_cache_key(kernel_key_cache, specialization, resolved)
        assert keys[expected] == compute_cache_key(kernel_key_cache, specialization, resolved)
    assert keys[False] != keys[True]
    assert len(kernel_key_cache) == 2
    assert options == raw


@pytest.mark.parametrize("initial,later,expected", [("0", "1", False), ("1", "0", True)])
def test_cache_key_reader_boolean_remains_frozen(initial, later, expected, monkeypatch, cpu_binder):
    backend, binder, _ = cpu_binder
    _, specialization, options = binder(16, swzl_bulk_reader=6)
    monkeypatch.setenv(READER_ENV, initial)
    resolved = backend.get_cache_key_options(options)
    key = compute_cache_key({}, specialization, resolved)
    monkeypatch.setenv(READER_ENV, later)
    assert resolved[READER_OPTION] is expected
    assert backend.get_cache_key_options(resolved) == resolved
    assert backend.parse_options(resolved).enable_tix_ldmatrix_swzl is expected
    assert backend.parse_options(options).enable_tix_ldmatrix_swzl is (not expected)
    assert compute_cache_key({}, specialization, resolved) == key


def test_base_backend_cache_key_options_are_unchanged():
    raw = {"num_warps": 8, "enable_fp_fusion": False, "arch": None}
    original = dict(raw)
    # Exercise the inherited NVIDIA/AMD behavior without constructing either backend.
    assert BaseBackend.get_cache_key_options(object(), raw) is raw
    assert raw == original


@pytest.mark.parametrize("env_value,expected", [("0", "false"), ("1", "true")])
def test_native_cache_invalidating_environment_includes_reader_knob(env_value, expected, monkeypatch):
    monkeypatch.delenv(READER_ENV, raising=False)
    assert READER_ENV not in get_cache_invalidating_env_vars()
    monkeypatch.setenv(READER_ENV, env_value)
    assert get_cache_invalidating_env_vars()[READER_ENV] == expected


@pytest.mark.parametrize('launch_hint', [None, 'bwd'])
def test_decorator_hint_keeps_precedence_over_launch_options(launch_hint, monkeypatch, cpu_binder):
    import importlib

    jit_module = importlib.import_module('triton.runtime.jit')
    backend, binder, params = cpu_binder
    monkeypatch.setattr(
        jit_module, 'driver',
        SimpleNamespace(active=SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda device: 0)))
    captured = {}

    def capture_compile(key, signature, device, constexprs, options, attrs, warmup):
        captured['hint'] = options.ppu_hint
        return None

    kernel = SimpleNamespace(debug=False, pre_run_hooks=[],
                             device_caches={0: ({}, {}, backend.target, backend, binder)}, ppu_hint='fwd',
                             params=params, _do_compile=capture_compile)
    kernel._pack_args = MethodType(JITFunction._pack_args, kernel)
    assert JITFunction.run(kernel, 16, grid=(1, ), warmup=True, ppu_hint=launch_hint) is None
    assert captured['hint'] == 'fwd'


@pytest.mark.parametrize("initial,later,expected", [("0", "1", False), ("1", "0", True)])
def test_jit_run_packs_the_reader_boolean_used_for_its_cache_key(initial, later, expected, monkeypatch, cpu_binder):
    import importlib

    jit_module = importlib.import_module("triton.runtime.jit")
    backend, binder, params = cpu_binder
    monkeypatch.setattr(
        jit_module, "driver",
        SimpleNamespace(active=SimpleNamespace(
            get_current_device=lambda: 0,
            get_current_stream=lambda device: 0,
        )))
    captured = {}

    def cache_key_then_change_environment(cache, specialization, options):
        captured["cache_options"] = dict(options)
        captured["specialization"] = list(specialization)
        key = compute_cache_key(cache, specialization, options)
        # Simulate an environment change between key generation and miss-time parsing.
        monkeypatch.setenv(READER_ENV, later)
        return key

    def capture_compile(key, signature, device, constexprs, options, attrs, warmup):
        captured["key"] = key
        captured["signature"] = signature
        captured["parsed_options"] = options
        return None

    monkeypatch.setattr(jit_module, "compute_cache_key", cache_key_then_change_environment)
    kernel = SimpleNamespace(
        debug=False,
        pre_run_hooks=[],
        device_caches={0: ({}, {}, backend.target, backend, binder)},
        ppu_hint=None,
        params=params,
        _do_compile=capture_compile,
    )
    kernel._pack_args = MethodType(JITFunction._pack_args, kernel)
    monkeypatch.setenv(READER_ENV, initial)
    assert JITFunction.run(kernel, 16, grid=(1, ), warmup=True, swzl_bulk_reader=6) is None
    assert captured["cache_options"][READER_OPTION] is expected
    assert captured["parsed_options"].enable_tix_ldmatrix_swzl is expected
    assert captured["parsed_options"].swzl_bulk_reader == 6
    assert captured["signature"] == {"value": "i32"}
    assert captured["key"] == compute_cache_key({}, captured["specialization"], captured["cache_options"])
