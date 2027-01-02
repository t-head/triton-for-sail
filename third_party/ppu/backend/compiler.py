# Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, ppu
from triton import knobs
from triton._utils import is_ppu_device
from triton._instrumentation import instrument as _instrument, is_enabled

from dataclasses import dataclass
import functools
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import re
import tempfile
import signal
import os
import subprocess
from pathlib import Path

instrument = functools.partial(_instrument, backend="ppu")


def min_dot_size(target: GPUTarget):

    def check_dot_compatibility(lhs_type, rhs_type) -> Tuple[int, int, int]:  # [m, n, k]
        lhs_bitwidth = lhs_type.scalar.primitive_bitwidth
        rhs_bitwidth = rhs_type.scalar.primitive_bitwidth
        assert lhs_bitwidth == rhs_bitwidth, "lhs and rhs bitwidth must be the same"
        # For small M/N the input we can still use tensorcores with padding.
        if lhs_bitwidth == 8:
            return (1, 1, 32)
        elif lhs_bitwidth == 64:
            return (1, 1, 4)
        elif lhs_bitwidth == 32:
            return (1, 1, 8)
        else:
            return (1, 1, 16)

    return check_dot_compatibility


def get_irformatter():
    binary = "sail-irformatter"
    paths = [
        os.environ.get("TRITON_IR_FORMATTER_PATH", ""),
        os.path.join(os.path.dirname(__file__), "bin", binary),
    ]
    for path in paths:
        if os.path.isfile(path):
            return path
    raise RuntimeError("Cannot find irformatter")


@functools.lru_cache()
def get_ppu_llc():
    binary = "ppu-llc"
    paths = [
        os.environ.get("TRITON_PPU_LLC_PATH", ""),
        os.path.join(os.path.dirname(__file__), "bin", binary),
    ]
    if ppu_sdk := os.environ.get("PPU_SDK"):
        paths.append(os.path.join(ppu_sdk, "bin", binary))
    for path in paths:
        if os.path.isfile(path):
            return path
    raise RuntimeError("Cannot find ppu-llc")


@functools.lru_cache()
def get_ppu_llc_version():
    version = subprocess.run([get_ppu_llc(), "--version"], check=False, capture_output=True, text=True).stdout
    return version


def _parse_version(version):
    return tuple(int(x) for x in version.split("."))


@functools.lru_cache()
def get_ppu_sdk_version():
    """Return the dotted version of the "sdk version" field reported by
    `ppu-llc --version`, or None if the field is missing.
    """
    match = re.search(r"^\s*sdk version:\s*(\d+(?:\.\d+)*)", get_ppu_llc_version(), re.MULTILINE)
    return match.group(1) if match else None


def ppu_sdk_version_at_least(version):
    """Whether `ppu-llc --version` reports an sdk version >= `version`.

    Returns False when the sdk version is not reported at all, so that
    features guarded by a version check stay disabled on older toolchains.
    """
    reported = get_ppu_sdk_version()
    if reported is None:
        return False
    reported, expected = _parse_version(reported), _parse_version(version)
    length = max(len(reported), len(expected))
    pad = lambda v: v + (0, ) * (length - len(v))
    return pad(reported) >= pad(expected)


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


PPU_ARCH_FROM_CAPABILITY = {
    80: "ppu001",
    89: "ppu0015",
    90: "ppu0017",
}


def ppu_arch_from_capability(capability: int):
    arch = PPU_ARCH_FROM_CAPABILITY.get(int(capability))
    if arch is None:
        raise RuntimeError(f"Unsupported compute capability {capability} for the PPU backend. "
                           f"Supported capabilities are {sorted(PPU_ARCH_FROM_CAPABILITY)}.")
    return arch


_NVVM_FPRND_IMM = {"0": "rz", "1": "rn", "2": "rp", "3": "rm"}
_NVVM_FADD_CALL_RE = re.compile(r"@llvm\.nvvm\.fadd((?:\.ftz)?(?:\.sat)?)\.(f32|f64)"
                                r"\(([^,]+,\s*[^,]+),\s*(?:/\*\s*rnd=(r[nzpm])\s*\*/\s*)?i32\s+([0-3])\)")
_NVVM_FADD_DECL_RE = re.compile(
    r"^declare\s+(float|double)\s+@llvm\.nvvm\.fadd((?:\.ftz)?(?:\.sat)?)\.(f32|f64)"
    r"\([^\n]*\)(.*)$", re.MULTILINE)
_LLVM_IMMARG_COMMENT_RE = re.compile(r"/\*\s*[a-zA-Z0-9_]+=[a-zA-Z0-9_.]+\s*\*/\s*")
_LLVM_CLMUL_DECL_RE = re.compile(r"^declare\s+[^\n]*@llvm\.clmul\.((?:v\d+)?i\d+)\([^\n]*\).*$", re.MULTILINE)
_LLVM_CLMUL_CALL_RE = re.compile(r"@llvm\.clmul\.((?:v\d+)?i\d+)\(")


def _emit_ppu_clmul_helper(sfx: str) -> str:
    m = re.fullmatch(r"(?:v(\d+))?i(\d+)", sfx)
    if not m:
        raise RuntimeError(f"Unsupported llvm.clmul suffix: {sfx}")
    vec_len_str, bits_str = m.groups()
    bits = int(bits_str)
    if vec_len_str is not None:
        vec_len = int(vec_len_str)
        ty = f"<{vec_len} x i{bits}>"
        zero = "zeroinitializer"
        one = "<" + ", ".join([f"i{bits} 1"] * vec_len) + ">"
    else:
        ty = f"i{bits}"
        zero = "0"
        one = "1"
    if bits == 1:
        return (f"define internal {ty} @__ppu_clmul_{sfx}({ty} %a, {ty} %b) alwaysinline {{\n"
                f"entry:\n"
                f"  %r = and {ty} %a, %b\n"
                f"  ret {ty} %r\n"
                f"}}")
    return (f"define internal {ty} @__ppu_clmul_{sfx}({ty} %a, {ty} %b) alwaysinline {{\n"
            f"entry:\n"
            f"  br label %loop\n"
            f"loop:\n"
            f"  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]\n"
            f"  %acc = phi {ty} [ {zero}, %entry ], [ %acc.next, %loop ]\n"
            f"  %a.cur = phi {ty} [ %a, %entry ], [ %a.next, %loop ]\n"
            f"  %b.cur = phi {ty} [ %b, %entry ], [ %b.next, %loop ]\n"
            f"  %lsb = and {ty} %b.cur, {one}\n"
            f"  %mask = sub {ty} {zero}, %lsb\n"
            f"  %term = and {ty} %a.cur, %mask\n"
            f"  %acc.next = xor {ty} %acc, %term\n"
            f"  %a.next = shl {ty} %a.cur, {one}\n"
            f"  %b.next = lshr {ty} %b.cur, {one}\n"
            f"  %i.next = add nuw nsw i32 %i, 1\n"
            f"  %cond = icmp ult i32 %i.next, {bits}\n"
            f"  br i1 %cond, label %loop, label %exit\n"
            f"exit:\n"
            f"  ret {ty} %acc.next\n"
            f"}}")


def _lower_llvm_clmul_for_ppu(llir: str) -> str:
    """Expand LLVM 21+ @llvm.clmul.* intrinsics for ppu-llc before hgbin codegen."""
    if "@llvm.clmul." not in llir:
        return llir
    emitted = set()

    def _replace_decl(m):
        sfx = m.group(1)
        if sfx in emitted:
            return ""
        emitted.add(sfx)
        return _emit_ppu_clmul_helper(sfx)

    llir = _LLVM_CLMUL_DECL_RE.sub(_replace_decl, llir)
    llir = _LLVM_CLMUL_CALL_RE.sub(r"@__ppu_clmul_\1(", llir)
    return llir


def _downgrade_llvm_ir_for_ppu(llir: str) -> str:
    """Rewrite LLVM 21+ NVVM intrinsics not understood by sail-irformatter / ppu-llc."""
    if "@llvm.nvvm.fadd." in llir:
        needed_decls: Dict[Tuple[str, str], set] = {}

        def _replace_call(m):
            mods, ty_tag, args, rnd_comment, rnd_imm = m.groups()
            rnd = rnd_comment or _NVVM_FPRND_IMM[rnd_imm]
            legacy_suffix = "f" if ty_tag == "f32" else "d"
            needed_decls.setdefault((ty_tag, mods), set()).add(rnd)
            return f"@llvm.nvvm.add.{rnd}{mods}.{legacy_suffix}({args})"

        llir = _NVVM_FADD_CALL_RE.sub(_replace_call, llir)

        def _replace_decl(m):
            ret_ty, mods, ty_tag, attrs = m.groups()
            legacy_suffix = "f" if ty_tag == "f32" else "d"
            rnds = sorted(needed_decls.get((ty_tag, mods), ()))
            return "\n".join(f"declare {ret_ty} @llvm.nvvm.add.{rnd}{mods}.{legacy_suffix}({ret_ty}, {ret_ty}){attrs}"
                             for rnd in rnds)

        llir = _NVVM_FADD_DECL_RE.sub(_replace_decl, llir)

    if "/*" in llir:
        llir = _LLVM_IMMARG_COMMENT_RE.sub("", llir)
    return llir


def llir_get_kernel_name(llir: str) -> str:
    '''
    Get kernel name from LLIR code.
    This Kernel name is required when launching the kernel.
    '''
    assert llir
    for line in llir.split('\n'):
        line = line.strip()
        if line.startswith('define void @'):
            return line.split('(')[0][13:]
        elif re.match(r'define \w+_kernel void @', line):
            return line.split('(')[0].split('@')[-1]


@dataclass(frozen=True)
class HGGCOptions:
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 3
    warp_size: int = 32
    # maxnreg corresponds to the tix parameter .maxnreg, which controls the
    # maximum number of 32-bit registers used by one thread.
    maxnreg: Optional[int] = None
    ppu_llc_options: Optional[str] = knobs.ppu.ppu_llc_options
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttgir|llir|tix})
    enable_fp_fusion: bool = True
    enable_reflect_ftz: bool = True  # ftz in libdevice
    launch_cooperative_grid: bool = False
    launch_pdl: bool = False
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    max_num_imprecise_acc_default: bool = None
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'ppu'
    sanitize_overflow: bool = True
    arch: str = None
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    ppu_hint: Tuple[str] = ()

    def __post_init__(self):
        default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            extern_libs['libdevice'] = knobs.ppu.libdevice_path or str(default_libdir / 'libdevice.ppu.bc')

        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in sorted(hash_dict["extern_libs"]))
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    @property
    def enable_iisan(self):
        return "iisan" in self.instrumentation_mode


class PPUBackend(BaseBackend):
    tma_desc_type = "ppuTmaDesc"

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "cuda" and is_ppu_device()

    def _parse_arch(self, arch):
        pattern = r"^sm(\d+)$"
        match = re.fullmatch(pattern, arch)
        if not match:
            raise ValueError(f"TRITON_OVERRIDE_ARCH must have the form {pattern}")
        return int(match.group(1))

    def get_target_name(self, options) -> str:
        capability = self._parse_arch(options.arch)
        return f"ppu:{capability}"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.binary_ext = "hgbin"

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if "instrumentation_mode" in opts and opts["instrumentation_mode"] == "consan":
            opts["debug"] = True
        if opts.get("launch_pdl"):
            raise ValueError("launch_pdl is unsupported on PPU")

        args = {'arch': knobs.runtime.override_arch or f"sm{self.target.arch}"}
        args.update({k: opts[k] for k in HGGCOptions.__dataclass_fields__.keys() if k in opts and opts[k] is not None})
        if args.get("instrumentation_mode", ""):
            # Instrumentation can require more registers than the user-specified limit.
            args["maxnreg"] = None
        capability = int(self._parse_arch(args["arch"]))

        if args.get("num_ctas", 1) > 1 and capability < 90:
            raise ValueError((f"num_ctas > 1 requires PPU0017 (capability 90). "
                              f"Current capability is {capability}. "
                              f"Please set num_ctas=1 or use PPU0017."))

        if "supported_fp8_dtypes" not in args:
            supported_fp8_dtypes = set(HGGCOptions.supported_fp8_dtypes)
            if capability >= 89:
                supported_fp8_dtypes.add("fp8e4nv")
            args["supported_fp8_dtypes"] = tuple(sorted(supported_fp8_dtypes))

        if "deprecated_fp8_dot_operand_dtypes" not in args:
            if capability >= 90:
                args["deprecated_fp8_dot_operand_dtypes"] = ("fp8e4b15", )

        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))

        args["max_num_imprecise_acc_default"] = 2**30 if capability == 90 else 0

        return HGGCOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        import triton.language.extra.ppu as ppu
        capability = int(self._parse_arch(options.arch))
        codegen_fns = {"convert_custom_types": ppu.convert_custom_float8, "min_dot_size": min_dot_size(self.target)}
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.ppu import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        ppu.load_dialects(ctx)
        instrument(ctx, point="load-dialects")

    @staticmethod
    def make_ttir(mod, metadata, opt, capability):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if capability // 10 < 9:
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, opt, capability):
        # Set maxnreg on all kernels, if it was provided.
        if opt.maxnreg is not None:
            mod.set_attr("ttg.maxnreg", ir.builder(mod.context).get_int32_attr(opt.maxnreg))

        pm = ir.pass_manager(mod.context)
        dump_enabled = pm.enable_debug()
        emuTF32 = (capability // 10 >= 8)
        passes.ttir.add_convert_to_ttgpuir(pm, f"ppu:{capability}", opt.num_warps, 32, opt.num_ctas)
        # optimize TTGIR
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        # TODO(Qingyi): Move PlanCTAPass to the front of CoalescePass
        ppu.passes.ttppugpuir.add_plan_cta(pm)
        if is_enabled(opt, "fpsan"):
            # PlanCTA needs the original dot for multi-CTA tiling. Instrument
            # it before AccelerateMatmul replaces it with a native PPU dot.
            passes.ttgpuir.add_fp_sanitizer(pm, opt.fpsan_homomorphic_casts)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        ppu.passes.ttgpuir.add_accelerate_matmul(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        ppu.passes.ttppugpuir.add_optimize_descriptor_encoding(pm)
        passes.ttir.add_loop_aware_cse(pm)
        if capability // 10 in [8, 9]:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            ppu.passes.ppu0017.add_ppu0017_warpspec(pm, opt.num_stages, dump_enabled)
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            passes.ttgpuir.add_schedule_loops(pm)
            passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled)
        else:
            passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.ttgpuir.add_coalesce_async_copy(pm)
        if capability // 10 >= 9:
            ppu.passes.ttppugpuir.add_tma_lowering(pm)
        ppu.passes.ttppugpuir.add_aiu_lowering(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        ppu.passes.ttgpuir.add_optimize_native_fp8_dot_b(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        ppu.passes.ttgpuir.add_ppu_reorder_instructions(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.common.add_symbol_dce(pm)
        ppu.passes.ttppugpuir.add_fence_insertion(pm, capability)
        passes.common.add_sccp(pm)
        passes.common.add_cse(pm)
        passes.common.add_canonicalizer(pm)
        if is_enabled(opt, "fpsan"):
            passes.ttgpuir.add_remove_layout_conversions(pm, True)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)

        if capability == 89:
            ppu.passes.ttgpuir.add_canonicalize_shared_layouts(pm)
        pm.run(mod, 'make_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    def gluon_to_ttgir(self, src, metadata, options, capability):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        ppu.passes.ttppugpuir.add_tma_lowering(pm)
        ppu.passes.ttppugpuir.add_aiu_lowering(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        if is_enabled(options, "fpsan"):
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)
        if any(is_enabled(options, mode) for mode in ["consan", "fpsan"]):
            passes.ttgpuir.add_remove_layout_conversions(pm, True)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)

        if capability == 89:
            ppu.passes.ttgpuir.add_canonicalize_shared_layouts(pm)
        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    def make_llir(self, src, metadata, options, capability):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        passes.ttgpuir.add_allocate_warp_groups(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        ppu.passes.ttgpuir.add_allocate_shared_memory_ppu(pm, capability)
        if is_enabled(options, "consan"):
            # Call ConcurrencySanitizerPass here, before allocating global scratch memory but after allocating tensor and shared
            passes.ttgpuir.add_concurrency_sanitizer(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        ppu.passes.ttppugpuir.add_proxy_fence_insertion(pm, capability)
        # instrumentation point here so we can override IRs above (e.g., ttir and ttgir)
        instrument(pm, point="ttgpuir-to-llvmir", context=mod.context)
        if capability == 89:
            # Instrumentation can introduce shared buffers after TTGIR canonicalization.
            ppu.passes.ttgpuir.add_canonicalize_shared_layouts(pm)
        ppu.passes.ttgpuir.add_to_llvmir(pm, capability, is_enabled(options, "fpsan"))
        ppu.passes.ttgpuir.add_convert_libdevice_func_to_ppu(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        ppu.passes.ttppugpuir.add_ppugpu_to_llvm(pm)
        ppu.passes.ttppugpuir.add_warp_specialize_to_llvm(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.convert.add_nvvm_to_llvm(pm)
        instrument(pm, point="llvmir-to-llvm", context=mod.context)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        pm.run(mod, 'make_llir')

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, 'make_llir.disable_line_info')

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        if knobs.compilation.enable_asan:
            raise RuntimeError(
                "Address Sanitizer Error: Address sanitizer is currently only supported on the AMD backend")
        llvm_mod = llvm.to_module(mod, context)
        ppu.attach_datalayout(llvm_mod)

        if options.enable_reflect_ftz:
            ppu.set_reflect_ftz(llvm_mod)

        shared_size = src.get_int_attr("ttg.shared")
        for k in llvm_mod.get_functions():
            if not k.is_declaration() and k.is_external_linkage():
                ppu.set_reqntid(k)
                ppu.set_smemsize(k, shared_size)
                if options.maxnreg is not None:
                    k.set_nvvm_maxnreg(options.maxnreg)
                    k.add_fn_attr("ppu-maxnreg", str(options.maxnreg))
                if options.ppu_hint == "fwd":
                    ppu.set_attn_fwd(k)
                elif options.ppu_hint == "bwd":
                    ppu.set_attn_bwd(k)

        if options.extern_libs and ppu.has_extern_deps(llvm_mod):
            paths = [path for (name, path) in options.extern_libs]
            llvm.link_extern_libs(llvm_mod, paths)

        # Cap LLVM SLP vectorization to PPU's 32-bit register width so native
        # packed 16-bit (<2 x half>/<2 x bfloat>) ops are preserved while
        # avoiding wide <8 x half>/<8 x bfloat> vectors unsupported by ppu-llc.
        llvm.optimize_module(
            llvm_mod,
            llvm.OPTIMIZE_O3,
            flags=["slp-max-reg-size=32", "slp-min-reg-size=32"],
            expand_masked_div_rem=True,
        )

        # Get some metadata
        # warp-specialization mutates num_warps
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            metadata["num_warps"] = total_num_warps
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["tmem_size"] = src.get_int_attr("ttg.tensor_memory_size") or 0
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1
        if knobs.compilation.dump_ir:
            llvm.add_version_info(llvm_mod)
        ret = _downgrade_llvm_ir_for_ppu(str(llvm_mod))
        metadata["name"] = llir_get_kernel_name(ret)
        del llvm_mod
        del context
        return ret

    def make_hgbin(self, src, metadata, opt, capability):
        src = _lower_llvm_clmul_for_ppu(src)
        with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".tix") as fsrc:
            fsrc.write(src)
            fsrc.flush()

            log_file = os.path.join(metadata.get("cache_dir"), metadata.get("cache_file_name") + ".log")

            irformatter = get_irformatter()
            fsrcformatted = fsrc.name + ".trans"
            format_cmd = f"{irformatter} {fsrc.name} -S -o {fsrcformatted}"
            try:
                subprocess.run(format_cmd, shell=True, check=True, capture_output=True, text=True)
                if knobs.ppu.dump_compile_log:
                    with open(log_file, "a") as f:
                        f.write(f"IR Formatter reproduce command: {format_cmd}\n")
            except subprocess.CalledProcessError as e:
                error_msg = (f"IR Formatter error: `{e.cmd}` failed with return code {e.returncode}\n"
                             f"IR Formatter stderr:\n{e.stderr or ''}\n"
                             f"IR Formatter reproduce command: {format_cmd}\n")
                with open(log_file, "a") as f:
                    f.write(error_msg)
                print(f"""

================================================================
{error_msg}

{src}
================================================================
please share the reproducer above with Triton project.
""")
                raise RuntimeError(error_msg) from e

            ppullc = get_ppu_llc()

            debug_info = []
            if knobs.compilation.disable_line_info:
                # This option is ignored if used without -lineinfo
                debug_info += ["-lineinfo", "-suppress-debug-info"]
            elif knobs.ppu.disable_ppu_llc_opt:
                # Synthesize complete debug info
                debug_info += ["-g"]
            else:
                # Only emit line info
                debug_info += ["-lineinfo"]

            fmad = [] if opt.enable_fp_fusion else ["--fmad=false"]

            extra_options = [
                "--ppu-backend-options", "--ppu-blksync-schedule-boundary=false", "--ppu-backend-options",
                "--ppu-enable-rewrite-partial-reg-uses=true", "--ppu-backend-options", "--ppu-max-vreg-count=256",
                "--ppu-backend-options", "--max-analysis-recursion-depth=7", "--ppu-backend-options",
                "--enable-threadIdx-x-div32-always-uniform=true"
            ]

            if ppu_sdk_version_at_least("2.2.0"):
                extra_options += [
                    "--ppu-backend-options",
                    "--disable-expensive-opts=true",
                ]

            # Disable ppu-llc optimizations if requested
            disable_opt = ["--opt-level", "0"] if knobs.ppu.disable_ppu_llc_opt else []

            # Accept more ppu-llc options if provided
            ppu_llc_extra_options = opt.ppu_llc_options.split(" ") if opt.ppu_llc_options else []

            arch = ppu_arch_from_capability(capability)

            fbin = fsrcformatted + ".o"

            ppullc_cmd = [
                ppullc,
                *debug_info,
                *fmad,
                *extra_options,
                "-v",
                *disable_opt,
                *ppu_llc_extra_options,
                f"--ppu-arch={arch}",
                fsrcformatted,
                "-o",
                fbin,
            ]
            ppullc_cmd = " ".join(ppullc_cmd)
            try:
                subprocess.run(ppullc_cmd, shell=True, check=True, capture_output=True, text=True)
                if knobs.ppu.dump_compile_log:
                    with open(log_file, "a") as f:
                        f.write(f"ppu-llc reproduce command: {ppullc_cmd}\n")
            except subprocess.CalledProcessError as e:
                error_msg = (f"ppu-llc error: `{e.cmd}` failed with return code {e.returncode}\n"
                             f"ppu-llc stderr:\n{e.stderr or ''}\n"
                             f"ppu-llc reproduce command: {ppullc_cmd}\n")
                with open(log_file, "a") as f:
                    f.write(error_msg)
                print(f"""

================================================================
{error_msg}

{src}
================================================================
please share the reproducer above with Triton project.
""")
                raise RuntimeError(error_msg) from e

            for path in (fsrc.name, fsrcformatted):
                if os.path.exists(path):
                    os.remove(path)

            with open(fbin, "rb") as f:
                hgbin = f.read()
            if os.path.exists(fbin):
                os.remove(fbin)
        return hgbin

    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["hgbin"] = lambda src, metadata: self.make_hgbin(src, metadata, options, self.target.arch)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, capability)

    @functools.lru_cache()
    def hash(self):
        version = get_ppu_llc_version()
        return f'{version}-{file_hash(get_irformatter())}-{self.target.arch}'
