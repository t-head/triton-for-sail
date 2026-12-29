# SPDX-License-Identifier: MIT
"""冻结可信 main 的 Torch Event 计时器；不导入候选 triton.testing。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
import platform
import sys
import time
import traceback
import zipfile
from pathlib import Path

# wheel 的解压体积在构建安装时已落盘；上限只约束单次读入与声明总量。
MAX_WHEEL_FILE = 8 * 1024 * 1024 * 1024
MAX_WHEEL_TOTAL = 16 * 1024 * 1024 * 1024


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("trusted_module_unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stream_digest(stream, limit, require):
    """分块计算摘要，共享库不整体读入内存；累计超过上限即拒绝。"""
    digest = hashlib.sha256()
    total = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        total += len(chunk)
        require(total <= limit, "wheel_expansion_limit")
        digest.update(chunk)
    return digest.digest()


def installed_digest(path, limit, require):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        return stream_digest(stream, limit, require)


def installed_identity(control, identity, request, side):
    import torch
    import triton._C.libtriton as extension

    import triton

    require = control.require
    venv = Path(identity["venv"]).resolve(strict=True)
    require(Path(sys.prefix).resolve() == venv, "wrong_venv")
    require(identity["request_id"] == request["request_id"] and identity["side"] == side, "installation_request")
    source_sha = request["base_sha"] if side == "OLD" else request["head_sha"]
    require(identity["source_sha"] == source_sha, "installation_source_sha")
    wheel = Path(identity["wheel"])
    wheel_data = control.bounded_read(wheel.parent, wheel.name, 1024 * 1024 * 1024)
    require(control.digest(wheel_data) == identity["wheel_sha256"], "wheel_digest_changed")
    require(identity["source_archive_sha256"] == request["source_archive_sha256"][side], "wheel_source_archive")
    require(not any("/source/python" in entry for entry in sys.path), "candidate_source_on_import_path")
    distribution = importlib.metadata.distribution("triton")
    root = Path(distribution.locate_file("")).resolve(strict=True)
    module_file = Path(triton.__file__).resolve(strict=True)
    extension_file = Path(extension.__file__).resolve(strict=True)
    for path in (root, module_file, extension_file):
        require(path.is_relative_to(venv), "image_or_other_side_triton")
    require(distribution.files is not None, "distribution_files_missing")
    listed = {str(path) for path in distribution.files}
    require(
        str(module_file.relative_to(root)) in listed and str(extension_file.relative_to(root)) in listed,
        "import_not_in_distribution")
    # wheel 与已安装 Triton 的源码/扩展逐项对应，拒绝仅匹配包名的镜像安装。
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and len(names) < 100000, "wheel_duplicate_or_limit")
        expected = {name for name in names if name.startswith("triton/") and not name.endswith("/")}
        require("triton/__init__.py" in expected and str(extension_file.relative_to(root)) in expected,
                "wheel_extension_missing")
        total = 0
        for name in sorted(expected):
            require(".." not in Path(name).parts and "\\" not in name, "wheel_path")
            info = archive.getinfo(name)
            total += info.file_size
            require(info.file_size <= MAX_WHEEL_FILE and total <= MAX_WHEEL_TOTAL, "wheel_expansion_limit")
            # 解压体积在构建安装时已落盘，上限只用于约束单次读入；逐项分块比对，不整体读入内存。
            with archive.open(name) as stream:
                packed = stream_digest(stream, MAX_WHEEL_FILE, require)
            require(installed_digest(root / name, MAX_WHEEL_FILE, require) == packed, "installed_wheel_file_mismatch")
    require(platform.python_version_tuple()[:2] == ("3", "12"), "python_version")
    require(torch.__version__.split("+")[0].split(".")[:2] == ["2", "14"], "torch_version")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one_visible_device_required")
    require(torch.cuda.current_device() == 0, "device_index")
    device = triton.runtime.driver.active.get_active_torch_device()
    require(torch.device(device).type == "cuda", "unsupported_event_backend")
    properties = torch.cuda.get_device_properties(0)
    uuid = getattr(properties, "uuid", None)
    require(uuid is not None and bool(str(uuid)), "device_uuid_unavailable_pilot_required")
    fingerprint = control.digest(str(uuid).encode())
    extension_digest = control.digest(installed_digest(extension_file, MAX_WHEEL_FILE, require))
    provenance = {
        "source_sha": source_sha, "control_sha": request["control_sha"], "suite_sha256": request["suite_sha256"],
        "manifest_sha256": request["manifest_sha256"], "image": request["image"], "board": request["board"], "python":
        platform.python_version(), "torch": torch.__version__, "sdk": "2.2.2", "sdk_source":
        "deployment_verified_image_contract", "event_backend": "torch.cuda", "device_index": 0, "device_fingerprint":
        fingerprint, "wheel_sha256": identity["wheel_sha256"], "extension_sha256": extension_digest,
        "source_archive_sha256": identity["source_archive_sha256"], "triton_file": str(module_file), "extension_file":
        str(extension_file), "distribution_root": str(root) + "/"
    }
    return torch, device, provenance


def torch_event_samples(torch, unit, timing, *, attempt=1):
    """独立 attempt 保留原样本；补采同时满足时间预算与最少样本数。"""
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("invalid_sampling_attempt")
    minimum_samples = timing["min_samples"] if attempt == 2 else 0
    for _ in range(timing["prewarm"]):
        unit.run()
    torch.cuda.synchronize()
    cache = torch.empty(timing["cache_clear"]["bytes"], dtype=torch.uint8, device="cuda:0")
    stream = torch.cuda.current_stream(0)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def sample():
        cache.zero_()
        start.record(stream)
        unit.run()
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end) * 1000.0

    warmed_ms = 0.0
    wall_start = time.monotonic()
    while warmed_ms < timing["warmup_ms"]:
        warmed_ms += sample() / 1000.0
        if time.monotonic() - wall_start > 60:
            raise RuntimeError("warmup_budget_exceeded")
    samples = []
    measured_ms = 0.0
    wall_start = time.monotonic()
    while ((measured_ms < timing["rep_ms"] or len(samples) < minimum_samples) and len(samples) < timing["max_samples"]):
        value = sample()
        # 不过滤、不舍入、不挑最佳，异常样本保留并由 schema 拒绝。
        samples.append(value)
        measured_ms += value / 1000.0
        if time.monotonic() - wall_start > 60:
            raise RuntimeError("sampling_budget_exceeded")
    # sub-10us 内核在 max_samples 截断后总时长可低于 rep 预算；样本数达上限即视为完成。
    if (measured_ms < timing["rep_ms"] and len(samples) < timing["max_samples"]) or len(samples) < minimum_samples:
        raise RuntimeError("sampling_count_budget_exhausted")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    # 可信 controller 的路径由调用方给出，不依赖本文件所在的目录层级。
    parser.add_argument("--control", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--side", choices=("OLD", "NEW"), required=True)
    parser.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    control_path = Path(args.control).resolve()
    repository = control_path.parents[2]
    control = load_module(control_path, "model_op_trusted_control")
    try:
        request = control.check_request(control.load_json(args.request))
        control.verify_local_control(request, repository)
        suite = Path(args.suite)
        control.check_staged_suite(suite.parent, request)
        manifest = control.load_json(suite / "ci_manifest.json")
        control.require(
            control.canonical(manifest) == control.canonical(
                {"schema_version": 1, "cases": control.DEFAULT_CASES, "timing": control.TIMING, "default_only": True}),
            "manifest_protocol_changed")
        control.require(args.instance in control.INSTANCES, "instance_not_accepted_for_ci")
        identity = control.load_json(args.identity)
        torch, device, provenance = installed_identity(control, identity, request, args.side)
        adapter = load_module(Path(__file__).with_name("bench_case.py"), "model_op_trusted_adapter")
        case = manifest["cases"][args.instance]
        unit = adapter.resolve(suite, args.instance, case["test"], case["tiling"], control.DEFAULT_CASES, device)
        unit.check(torch.cuda.synchronize)
        output = Path(args.output)
        control.require(not output.exists(), "measurement_output_exists")
        records = []
        for attempt in range(1, control.TIMING["max_attempts"] + 1):
            samples = torch_event_samples(torch, unit, control.TIMING, attempt=attempt)
            stats = control.sample_stats(samples)
            record = {
                "schema_version": 1, "request_id": request["request_id"], "instance": args.instance, "dtype":
                case["dtype"], "test": case["test"], "tiling": case["tiling"], "side": args.side, "round": args.round,
                "attempt": attempt, "correctness": "passed", "status":
                "ok" if len(samples) >= control.TIMING["min_samples"] else "insufficient_samples", "scope":
                case["scope"], "timing": control.TIMING, "raw_samples_us": samples, **stats, "provenance": provenance
            }
            control.validate_record(record, request, (args.instance, args.side, args.round), attempt)
            records.append(record)
            control.atomic_bytes(output, b"".join(control.canonical(item) + b"\n" for item in records))
            if record["status"] == "ok":
                return 0
        raise control.Rejected("insufficient_samples")
    except Exception as exc:  # noqa: BLE001
        # 候选导入、JIT及设备调用的异常类型无法穷举；此进程边界统一脱敏并返回1。
        # 仅捕获 Exception，SystemExit/KeyboardInterrupt 仍传播，不转成成功结果。
        # 详细异常不进入公共产物；控制端标记进程失败并保留已完成轮次。
        code = str(exc) if isinstance(exc, control.Rejected) else "correctness_or_measurement_failed"
        print("model-op-measurement: " + code, file=sys.stderr)
        if os.environ.get("MODEL_OP_TRACEBACK") == "1":
            # 仅 push 调试路径由 controller 开启；日志留在 NAS，不进入报告产物。
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
