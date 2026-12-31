# SPDX-License-Identifier: MIT
"""CPU 错误路径测试；由 Verify 执行，不需要 Torch、PPU 或编译器构建。"""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

PATH = Path(__file__).resolve().parents[1] / "model_op_perf.py"
SPEC = importlib.util.spec_from_file_location("model_op_perf_under_test", PATH)
CONTROL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTROL)
TIMER_PATH = PATH.parents[2] / "python/benchmark/model_op/measurement.py"
TIMER_SPEC = importlib.util.spec_from_file_location("model_op_timer_under_test", TIMER_PATH)
TIMER = importlib.util.module_from_spec(TIMER_SPEC)
TIMER_SPEC.loader.exec_module(TIMER)
SUITE_ROOT = TIMER_PATH.parent
ADAPTER_SPEC = importlib.util.spec_from_file_location("model_op_adapter_under_test", SUITE_ROOT / "bench_case.py")
ADAPTER = importlib.util.module_from_spec(ADAPTER_SPEC)
ADAPTER_SPEC.loader.exec_module(ADAPTER)
EXPECTED_INVENTORY = (
    "attn_bwd_triton_basic",
    "attn_fwd_aiu_triton_basic",
    "attn_fwd_triton_basic",
    "block_scale_fp4_matmul_aiu_triton_basic",
    "block_scale_fp4_matmul_reshape_aiu_triton_basic",
    "block_scale_fp4_matmul_triton_basic",
    "bmm_kernel_triton_vllm",
    "causal_conv1d_fwd_kernel_triton_sglang",
    "chunk_fwd_kernel_h_reduction_triton_fla",
    "chunk_local_cumsum_scalar_kernel_triton_fla",
    "chunk_scan_fwd_kernel_triton_vllm",
    "elementwise_mul_kernel_triton_fla",
    "fused_add_rms_norm_forward_kernel_triton_liger",
    "fused_moe_kernel_triton_vllm",
    "fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm",
    "fwd_kernel_triton_sglang_extend_attention",
    "kernel_paged_attention_2d_triton_vllm",
    "layer_norm_backward_kernel_triton_liger",
    "masked_compaction_triton_triton_kernels",
    "matmul_aiu_kernel_triton_basic",
    "matmul_kernel_descriptor_persistent_triton_basic",
    "matmul_kernel_triton_basic",
    "mean_kernel_triton_vllm",
    "parallel_nsa_fwd_kernel_triton_fla",
    "rms_norm_kernel_triton_vllm",
    "softmax_single_block_forward_kernel_triton_liger",
    "topk_backward_triton_triton_kernels",
    "triton_rope_triton_liger",
)


def request():
    value = {
        "schema_version": 1, "repository": "owner/repo", "base_sha": "a" * 40, "head_sha": "b" * 40, "control_sha":
        "c" * 40, "actor": "maintainer", "actor_id": 1, "event_name": "workflow_dispatch", "pr_number": None,
        "comment_id": None, "approval_body": None, "run_id": "123", "run_attempt": "1", "board": "ZW-M890P", "image":
        "registry.example/ppu@sha256:" + "d" * 64, "deployment_confirmed": True, "source_archive_sha256":
        {"OLD": "e" * 64, "NEW": "f" * 64}
    }
    for field in ("suite_sha256", "manifest_sha256", "controller_sha256", "timer_sha256", "adapter_sha256"):
        value[field] = "1" * 64
    value["request_id"] = CONTROL.seal_request(value)
    return value


def record(req, instance=None, side="OLD", round_index=1, attempt=1, samples=None):
    instance = instance or CONTROL.INSTANCES[0]
    case = CONTROL.DEFAULT_CASES[instance]
    samples = list(samples if samples is not None else range(5000, 5020))
    root = f"/workspace/model-op-perf/{side}/venv/lib/python3.12/site-packages/"
    provenance = {
        "source_sha": req["base_sha"] if side == "OLD" else req["head_sha"], "control_sha": req["control_sha"],
        "suite_sha256": req["suite_sha256"], "manifest_sha256": req["manifest_sha256"], "image": req["image"], "board":
        req["board"], "python": "3.12.8", "torch": "2.14.1", "sdk": "2.2.2", "sdk_source":
        "deployment_verified_image_contract", "event_backend": "torch.cuda", "device_index": 0, "device_fingerprint":
        "2" * 64, "wheel_sha256": "3" * 64, "extension_sha256": "4" * 64, "source_archive_sha256":
        req["source_archive_sha256"][side], "triton_file": root + "triton/__init__.py", "extension_file":
        root + "triton/_C/libtriton.so", "distribution_root": root
    }
    return {
        "schema_version": 1, "request_id": req["request_id"], "instance": instance, "dtype": case["dtype"], "test":
        copy.deepcopy(case["test"]), "tiling": copy.deepcopy(case["tiling"]), "side": side, "round": round_index,
        "attempt": attempt, "correctness": "passed", "status": "ok" if len(samples) >= 20 else "insufficient_samples",
        "scope": case["scope"], "timing": copy.deepcopy(CONTROL.TIMING), "raw_samples_us": samples,
        **CONTROL.sample_stats(samples), "provenance": provenance
    }


def complete_directory(root, req):
    CONTROL.write_json(root / "request.json", req)
    for name in CONTROL.expected_logs():
        CONTROL.atomic_bytes(root / name, b"private-candidate-output\n")
    processes = []
    for round_index, sides in enumerate(CONTROL.ORDER, 1):
        for side in sides:
            for instance in CONTROL.INSTANCES:
                processes.append({"instance": instance, "side": side, "round": round_index, "status": "succeeded"})
                item = record(req, instance, side, round_index)
                CONTROL.atomic_bytes(root / f"{instance}.{side}.r{round_index}.jsonl", CONTROL.canonical(item) + b"\n")
    CONTROL.write_json(root / "completion.json", {
        "schema_version": 1, "request_id": req["request_id"], "processes": processes, "status": "succeeded", "error":
        None
    })


def report_fixture(root, req, succeeded=False, missing=None):
    incoming = root / "incoming"
    incoming.mkdir()
    complete_directory(incoming, req)
    if missing:
        os.rename(incoming / missing, root / "removed")
    CONTROL.write_json(root / "approval.json", req)
    args = mock.Mock(request=root / "approval.json", repository="unused", results=incoming, output=root / "bundle",
                     cluster_status="succeeded" if succeeded else "failed")
    with mock.patch.object(CONTROL, "verify_local_control"), mock.patch.dict(os.environ, {}, clear=True):
        if succeeded and not missing:
            CONTROL.report(args)
        else:
            with unittest.TestCase().assertRaises(CONTROL.Rejected):
                CONTROL.report(args)
    return args.output


class SchemaTests(unittest.TestCase):

    def setUp(self):
        self.req = request()
        self.item = record(self.req)
        self.key = (CONTROL.INSTANCES[0], "OLD", 1)

    def test_valid_request_and_samples(self):
        self.assertEqual(CONTROL.check_request(self.req), self.req)
        self.assertEqual(CONTROL.validate_record(self.item, self.req, self.key, 1), self.item)
        self.assertEqual(self.item["n"], len(self.item["raw_samples_us"]))
        self.assertEqual(self.item["cv"], self.item["std_us"] / self.item["mean_us"])

    def test_request_mutation_rejected(self):
        self.req["head_sha"] = "f" * 40
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.check_request(self.req)

    def test_image_reference_and_deployment_disabled(self):
        # tag 与 digest 两种固定形式均接受；裸仓库名/坏摘要长度拒绝。
        tagged = request()
        tagged["image"] = "registry.example/ppu:2.14.1-sdk2.2.2"
        tagged["request_id"] = CONTROL.seal_request(tagged)
        self.assertEqual(CONTROL.check_request(tagged), tagged)
        for field, value in (("image", "registry.example/ppu"), ("image", "registry.example/ppu@sha256:" + "d" * 63),
                             ("deployment_confirmed", False)):
            with self.subTest(field=field):
                req = request()
                req[field] = value
                req["request_id"] = CONTROL.seal_request(req)
                with self.assertRaises(CONTROL.Rejected):
                    CONTROL.check_request(req)

    def test_full_sha_and_explicit_command(self):
        for value in ("a" * 7, "a" * 39, "z" * 40, "a" * 40 + ";cmd"):
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.full_sha(value)
        self.assertIsNotNone(CONTROL.COMMAND.fullmatch("@ppu-regression " + "a" * 40))
        for command in ("please @ppu-regression " + "a" * 40, "@ppu-regression aaaaaaa",
                        "@ppu-regression " + "a" * 40 + "\nextra"):
            self.assertIsNone(CONTROL.COMMAND.fullmatch(command))

    def test_nan_zero_negative_bool_and_statistic_mismatch(self):
        for sample in (float("nan"), float("inf"), 0, -1, True):
            with self.subTest(sample=sample):
                item = copy.deepcopy(self.item)
                item["raw_samples_us"][0] = sample
                with self.assertRaises(CONTROL.Rejected):
                    CONTROL.validate_record(item, self.req, self.key, 1)
        for field in ("n", "p50_us", "mean_us", "std_us", "cv"):
            item = copy.deepcopy(self.item)
            item[field] += 1
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.validate_record(item, self.req, self.key, 1)

    def test_correctness_skip_units_tiling_and_provenance(self):
        for field, value in (("correctness", "skipped"), ("correctness", "failed"), ("round", True), ("dtype", "bf16"),
                             ("scope", "pure_kernel")):
            item = copy.deepcopy(self.item)
            item[field] = value
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.validate_record(item, self.req, self.key, 1)
        item = copy.deepcopy(self.item)
        item["timing"]["unit"] = "ms"
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.validate_record(item, self.req, self.key, 1)
        item = copy.deepcopy(self.item)
        item["provenance"]["triton_file"] = "/image/triton/__init__.py"
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.validate_record(item, self.req, self.key, 1)

    def test_retry_is_separate_and_cannot_pick_best(self):
        first = record(self.req, samples=[60000, 70000])
        second = record(self.req, attempt=2)
        data = CONTROL.canonical(first) + b"\n" + CONTROL.canonical(second) + b"\n"
        self.assertEqual(len(CONTROL.parse_process(data, self.req, self.key)), 2)
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.parse_process(CONTROL.canonical(self.item) + b"\n" + CONTROL.canonical(second), self.req, self.key)
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.parse_process(CONTROL.canonical(first), self.req, self.key)

    def test_sample_count_without_rep_budget_is_rejected(self):
        item = record(self.req, samples=[1.0] * 20)
        with self.assertRaisesRegex(CONTROL.Rejected, "sampling_budget_incomplete"):
            CONTROL.validate_record(item, self.req, self.key, 1)

    def test_deep_json_and_unrepresentable_sample_rejected(self):
        with self.assertRaisesRegex(CONTROL.Rejected, "invalid_json"):
            CONTROL.parse_json(b"[" * 2000 + b"0" + b"]" * 2000)
        item = copy.deepcopy(self.item)
        item["raw_samples_us"][0] = 10**400
        with self.assertRaisesRegex(CONTROL.Rejected, "invalid_sample"):
            CONTROL.validate_record(item, self.req, self.key, 1)
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.sample_stats([1e308] * 20)

    def test_json_size_limit(self):
        with self.assertRaisesRegex(CONTROL.Rejected, "json_size_limit"):
            CONTROL.parse_json(b" " * (CONTROL.MAX_JSON + 1))

    def test_duplicate_json_keys_and_extra_record_fields(self):
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.parse_json(b'{"n":1,"n":2}')
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.parse_json(b'{"n":NaN}')
        self.item["gate"] = "pass"
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.validate_record(self.item, self.req, self.key, 1)


class TimerTests(unittest.TestCase):

    def test_slow_retry_reaches_twenty_separate_samples(self):
        torch = mock.Mock()
        torch.cuda.Event.return_value.elapsed_time.return_value = 60.0
        unit = mock.Mock()
        with mock.patch.object(TIMER.time, "monotonic", return_value=0):
            first = TIMER.torch_event_samples(torch, unit, CONTROL.TIMING, attempt=1)
            second = TIMER.torch_event_samples(torch, unit, CONTROL.TIMING, attempt=2)
        self.assertEqual(first, [60000.0] * 2)
        self.assertEqual(second, [60000.0] * 20)
        self.assertEqual(unit.run.call_count, 2 * CONTROL.TIMING["prewarm"] + 2 + 2 + 20)
        self.assertEqual(torch.empty.return_value.zero_.call_count, 2 + 2 + 20)
        req = request()
        key = (CONTROL.INSTANCES[0], "OLD", 1)
        records = [record(req, samples=first), record(req, attempt=2, samples=second)]
        parsed = CONTROL.parse_process(b"".join(CONTROL.canonical(item) + b"\n" for item in records), req, key)
        self.assertEqual([item["n"] for item in parsed], [2, 20])
        self.assertEqual(parsed[-1]["raw_samples_us"], second)

    def test_fast_first_attempt_still_uses_full_rep_budget(self):
        torch = mock.Mock()
        torch.cuda.Event.return_value.elapsed_time.return_value = 1.0
        with mock.patch.object(TIMER.time, "monotonic", return_value=0):
            samples = TIMER.torch_event_samples(torch, mock.Mock(), CONTROL.TIMING)
        self.assertEqual(samples, [1000.0] * 100)

    def test_retry_does_not_bypass_count_or_wall_limits(self):
        torch = mock.Mock()
        torch.cuda.Event.return_value.elapsed_time.return_value = 60.0
        timing = copy.deepcopy(CONTROL.TIMING)
        timing["max_samples"] = 3
        with mock.patch.object(TIMER.time, "monotonic", return_value=0), \
                self.assertRaisesRegex(RuntimeError, "sampling_count_budget_exhausted"):
            TIMER.torch_event_samples(torch, mock.Mock(), timing, attempt=2)
        with mock.patch.object(TIMER.time, "monotonic", side_effect=[0, 0, 0, 61]), \
                self.assertRaisesRegex(RuntimeError, "sampling_budget_exceeded"):
            TIMER.torch_event_samples(torch, mock.Mock(), CONTROL.TIMING, attempt=2)

    def test_invalid_attempt_is_rejected_before_device_access(self):
        for attempt in (True, 0, 3, "2"):
            with self.subTest(attempt=attempt):
                torch = mock.Mock()
                with self.assertRaisesRegex(ValueError, "invalid_sampling_attempt"):
                    TIMER.torch_event_samples(torch, mock.Mock(), CONTROL.TIMING, attempt=attempt)
                self.assertEqual(torch.mock_calls, [])


class AuthorizationTests(unittest.TestCase):

    def setUp(self):
        self.api = CONTROL.GitHub("owner/repo", "test-token-not-real")
        self.pr = {
            "state": "open", "merged": False, "base": {"ref": "main", "repo": {"full_name": "owner/repo"}}, "head":
            {"sha": "b" * 40, "repo": {"full_name": "owner/repo"}}
        }

    def test_fork_closed_merged_and_head_race(self):
        for edit in (lambda p: p["head"].update(repo={"full_name": "fork/repo"}), lambda p: p.update(state="closed"),
                     lambda p: p.update(merged=True), lambda p: p["head"].update(sha="e" * 40),
                     lambda p: p["base"].update(ref="other")):
            pr = copy.deepcopy(self.pr)
            edit(pr)
            with mock.patch.object(self.api, "call", return_value=pr), self.assertRaises(CONTROL.Rejected):
                self.api.trusted_pr(1, "b" * 40)
        with mock.patch.object(self.api, "call", return_value=self.pr):
            self.assertEqual(self.api.trusted_pr(1, "b" * 40), self.pr)

    def test_permission_is_not_author_association(self):
        for permission in ("read", "triage", "none"):
            with mock.patch.object(self.api, "call", return_value={"permission": permission, "user": {"id": 1}}), \
                    self.assertRaises(CONTROL.Rejected):
                self.api.permission("maintainer")
        for permission in ("write", "maintain", "admin"):
            with mock.patch.object(self.api, "call", return_value={"permission": permission, "user": {"id": 1}}):
                self.assertEqual(self.api.permission("maintainer"), 1)

    def test_stale_publish_revalidation(self):
        req = request()
        req["pr_number"] = 1
        with mock.patch.object(self.api, "permission", return_value=1), \
                mock.patch.object(self.api, "main", return_value="c" * 40), \
                mock.patch.object(self.api, "ancestor", return_value=True), \
                mock.patch.object(self.api, "trusted_pr", side_effect=CONTROL.Rejected("approved_head_changed")), \
                self.assertRaises(CONTROL.Rejected):
            CONTROL.revalidate_request(self.api, req)

    def test_newer_frozen_request_blocks_without_published_bot_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            req["pr_number"] = 1
            req["request_id"] = CONTROL.seal_request(req)
            bundle = report_fixture(root, req)
            args = mock.Mock(request=root / "approval.json", repository="unused", report=bundle,
                             compare_result="failure")
            env = {
                "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN":
                "test-token-not-real"
            }
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL, "revalidate_request"), mock.patch.object(CONTROL, "current_run_evidence"), \
                    mock.patch.object(CONTROL, "latest_request", side_effect=CONTROL.Rejected("stale_report_newer_frozen_request")), \
                    mock.patch.object(CONTROL.GitHub, "call") as api:
                with self.assertRaisesRegex(CONTROL.Rejected, "stale_report_newer_frozen_request"):
                    CONTROL.publish(args)
                api.assert_not_called()

    def test_publish_report_rejects_boolean_identity(self):
        for mutation in (lambda result: result.update(schema_version=True),
                         lambda result: result["request"].update(actor_id=True)):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req = request()
                CONTROL.write_json(root / "request.json", req)
                result = {"schema_version": 1, "request": copy.deepcopy(req), "status": "failed"}
                mutation(result)
                CONTROL.write_json(root / "report.json", result)
                args = mock.Mock(request=root / "request.json", repository="unused", report=root,
                                 compare_result="failure")
                env = {
                    "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN":
                    "test-token-not-real"
                }
                with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(CONTROL, "verify_local_control"), \
                        mock.patch.object(CONTROL, "revalidate_request"), \
                        mock.patch.object(CONTROL.GitHub, "call") as api:
                    with self.assertRaisesRegex(CONTROL.Rejected, "publish_report_identity"):
                        CONTROL.publish(args)
                    api.assert_not_called()

    def test_base_suite_missing_does_not_fallback_to_head(self):
        with mock.patch.object(CONTROL, "git", return_value=b"") as git:
            with self.assertRaisesRegex(CONTROL.Rejected, "base_suite_missing"):
                CONTROL.suite_snapshot("unused", "a" * 40)
            self.assertEqual(git.call_args.args[3], "a" * 40)


class FilesAndReportTests(unittest.TestCase):

    def test_nofollow_parent_leaf_hardlink_oversize(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            real = root / "real"
            real.mkdir()
            (real / "ok.json").write_bytes(b"{}")
            (root / "linked").symlink_to(real, target_is_directory=True)
            with self.assertRaises(OSError):
                CONTROL.bounded_read(root / "linked", "ok.json")
            (real / "link.json").symlink_to(real / "ok.json")
            with self.assertRaises(OSError):
                CONTROL.bounded_read(real, "link.json")
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.bounded_read(real, "ok.json", 1)
            os.link(real / "ok.json", real / "hard.json")
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.bounded_read(real, "hard.json")
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.bounded_read(real, "../ok.json")

    def test_timeout_group_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaisesRegex(CONTROL.Rejected, "process_timeout"):
                CONTROL.run_process([sys.executable, "-I", "-c", "import time; time.sleep(30)"], root,
                                    {"PATH": os.environ.get("PATH", "")}, root / "timeout.log", 0.1)

    def test_delivery_error_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "record.json").write_bytes(b"{}")
            with mock.patch.object(CONTROL, "atomic_bytes", side_effect=OSError("simulated")), \
                    self.assertRaises(OSError):
                CONTROL.transfer(root, root / "remote", "record.json")

    def test_delivery_failure_does_not_hide_other_completed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            names = ["failed.log", "completed.jsonl", "completion.json"]
            for name in names:
                CONTROL.atomic_bytes(root / name, b"{}")

            def deliver(local, remote, name, limit):
                if name == "failed.log":
                    raise OSError("simulated")

            with mock.patch.object(CONTROL, "transfer", side_effect=deliver) as transfer, \
                    self.assertRaisesRegex(CONTROL.Rejected, "result_delivery_failed"):
                CONTROL.transfer_available(root, root / "remote", names)
            self.assertEqual([call.args[2] for call in transfer.call_args_list], names)

    def test_completion_write_failure_still_delivers_finished_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            local = root / "local"
            remote = root / "remote"
            instance = CONTROL.INSTANCES[0]
            stem = f"{instance}.OLD.r1"
            CONTROL.atomic_bytes(local / (stem + ".log"), b"private-log")
            CONTROL.atomic_bytes(local / (stem + ".jsonl"), b"{}\n")
            completion = {"processes": []}
            with mock.patch.object(CONTROL, "write_json", side_effect=OSError("simulated")), \
                    self.assertRaises(OSError):
                CONTROL.finish_process(local, remote, completion, instance, "OLD", 1, "succeeded")
            self.assertEqual(completion["processes"],
                             [{"instance": instance, "side": "OLD", "round": 1, "status": "succeeded"}])
            self.assertEqual(CONTROL.bounded_read(remote, stem + ".log"), b"private-log")
            self.assertEqual(CONTROL.bounded_read(remote, stem + ".jsonl"), b"{}\n")
            self.assertFalse((remote / "completion.json").exists())

    def test_source_archive_path_attack(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            archive = root / "source.tar"
            with tarfile.open(archive, "w") as stream:
                entry = tarfile.TarInfo("../escape")
                entry.size = 0
                stream.addfile(entry)
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.extract_source(archive, root / "source")
            self.assertFalse((root / "escape").exists())

    def test_all_processes_and_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            incoming = root / "incoming"
            incoming.mkdir()
            req = request()
            complete_directory(incoming, req)
            rows, _, records = CONTROL.reconcile(incoming, req, root / "artifacts")
            self.assertEqual(len(records), 6 * len(CONTROL.INSTANCES))
            self.assertEqual(len(rows), len(CONTROL.INSTANCES))
            self.assertEqual(rows[0]["speedup_old_over_new"], 1)
            self.assertEqual(rows[0]["time_change_new_over_old_minus_1"], 0)
            self.assertEqual(len(rows[0]["OLD"]["within_process_cv"]), 3)
            self.assertEqual(rows[0]["OLD"]["cross_round_p50_cv"], 0)

    def test_missing_log_fails_but_preserves_valid_raw_and_safe_log_index(self):
        for missing_name in ("OLD.venv.log", "NEW.install.log", f"{CONTROL.INSTANCES[0]}.OLD.r1.log"):
            with self.subTest(missing_name=missing_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                incoming = root / "incoming"
                incoming.mkdir()
                req = request()
                complete_directory(incoming, req)
                os.rename(incoming / missing_name, root / "missing.log")
                with self.assertRaisesRegex(CONTROL.Rejected, "missing_process_logs"):
                    CONTROL.reconcile(incoming, req, root / "artifacts")
                args = mock.Mock(request=root / "request.json", repository="unused", results=incoming,
                                 output=root / "partial", cluster_status="succeeded")
                CONTROL.write_json(args.request, req)
                with mock.patch.object(CONTROL, "verify_local_control"), \
                        mock.patch.dict(os.environ, {}, clear=True), \
                        self.assertRaisesRegex(CONTROL.Rejected, "comparison_failed_partial_report_delivered"):
                    CONTROL.report(args)
                result = CONTROL.load_json(root / "partial/report.json")
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["errors"], ["missing_process_logs"])
                self.assertEqual(len(list((root / "partial").glob("*.jsonl"))), 6 * len(CONTROL.INSTANCES))
                self.assertEqual({item["name"]
                                  for item in result["private_log_metadata"]},
                                 CONTROL.expected_logs() - {missing_name})
                self.assertNotIn(b"private-candidate-output", (root / "partial/process.log").read_bytes())
                self.assertEqual(set((root / "partial").glob("*.log")), {root / "partial/process.log"})

    def test_partial_raw_delivery_failure_is_explicit_and_other_files_continue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            incoming = root / "incoming"
            incoming.mkdir()
            req = request()
            complete_directory(incoming, req)
            os.rename(incoming / "OLD.venv.log", root / "missing.log")
            output = root / "partial"
            args = mock.Mock(request=root / "request.json", repository="unused", results=incoming, output=output,
                             cluster_status="failed")
            CONTROL.write_json(args.request, req)
            failed_name = f"{CONTROL.INSTANCES[0]}.OLD.r1.jsonl"
            original_write = CONTROL.atomic_bytes
            attempted = []

            def deliver(path, data):
                path = Path(path)
                if path.suffix == ".jsonl":
                    attempted.append(path.name)
                if path == output / failed_name:
                    raise OSError("simulated")
                return original_write(path, data)

            with mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL, "atomic_bytes", side_effect=deliver), \
                    mock.patch.dict(os.environ, {}, clear=True), \
                    self.assertRaisesRegex(CONTROL.Rejected, "comparison_failed_partial_report_delivered"):
                CONTROL.report(args)
            result = CONTROL.load_json(output / "report.json")
            self.assertEqual(result["errors"], ["missing_process_logs", "partial_raw_delivery_failed"])
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(attempted), 6 * len(CONTROL.INSTANCES))
            self.assertEqual(len(list(output.glob("*.jsonl"))), 6 * len(CONTROL.INSTANCES) - 1)
            self.assertFalse((output / failed_name).exists())

    def test_delivered_request_and_completion_reject_boolean_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            incoming = root / "incoming"
            incoming.mkdir()
            req = request()
            complete_directory(incoming, req)
            changed = copy.deepcopy(req)
            changed["schema_version"] = True
            CONTROL.write_json(incoming / "request.json", changed)
            with self.assertRaisesRegex(CONTROL.Rejected, "delivered_request_changed"):
                CONTROL.reconcile(incoming, req, root / "artifacts")
            CONTROL.write_json(incoming / "request.json", req)
            completion = CONTROL.load_json(incoming / "completion.json")
            completion["schema_version"] = True
            CONTROL.write_json(incoming / "completion.json", completion)
            with self.assertRaisesRegex(CONTROL.Rejected, "completion_identity"):
                CONTROL.reconcile(incoming, req, root / "artifacts")

    def test_cluster_failure_has_no_duplicate_log_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            incoming = root / "incoming"
            incoming.mkdir()
            req = request()
            complete_directory(incoming, req)
            args = mock.Mock(request=root / "request.json", repository="unused", results=incoming,
                             output=root / "partial", cluster_status="failed")
            CONTROL.write_json(args.request, req)
            with mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(CONTROL.Rejected):
                CONTROL.report(args)
            result = CONTROL.load_json(root / "partial/report.json")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["errors"], ["cluster_not_succeeded"])
            self.assertEqual(len(result["private_log_metadata"]), len(CONTROL.expected_logs()))
            self.assertEqual(len({item["name"]
                                  for item in result["private_log_metadata"]}), len(CONTROL.expected_logs()))

    def test_missing_duplicate_extra_and_partial_failure_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            incoming = root / "incoming"
            incoming.mkdir()
            req = request()
            complete_directory(incoming, req)
            name = f"{CONTROL.INSTANCES[0]}.OLD.r1.jsonl"
            os.rename(incoming / name, root / "removed.jsonl")
            with self.assertRaises(OSError):
                CONTROL.reconcile(incoming, req, root / "artifacts")
            args = mock.Mock(request=root / "request.json", repository="unused", results=incoming,
                             output=root / "partial", cluster_status="failed")
            CONTROL.write_json(args.request, req)
            with mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(CONTROL.Rejected):
                CONTROL.report(args)
            partial = CONTROL.load_json(root / "partial/report.json")
            self.assertEqual(partial["status"], "failed")
            self.assertTrue((root / "partial/junit.xml").exists())
            self.assertEqual(len(list((root / "partial").glob("*.jsonl"))), 6 * len(CONTROL.INSTANCES) - 1)
            os.rename(root / "removed.jsonl", incoming / name)
            (incoming / "extra.jsonl").write_bytes(b"{}")
            with self.assertRaisesRegex(CONTROL.Rejected, "unexpected_result_file"):
                CONTROL.reconcile(incoming, req, root / "artifacts")
            os.rename(incoming / "extra.jsonl", root / "extra.jsonl")
            completion = CONTROL.load_json(incoming / "completion.json")
            completion["processes"][1] = completion["processes"][0]
            CONTROL.write_json(incoming / "completion.json", completion)
            with self.assertRaisesRegex(CONTROL.Rejected, "process_set_mismatch"):
                CONTROL.reconcile(incoming, req, root / "artifacts")


class Delivery721Tests(unittest.TestCase):

    def test_each_required_output_write_failure_never_commits_success(self):
        for failed in sorted(CONTROL.REPORT_OUTPUTS | set(CONTROL.raw_names())):
            with self.subTest(output=failed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req = request()
                incoming = root / "incoming"
                incoming.mkdir()
                complete_directory(incoming, req)
                CONTROL.write_json(root / "approval.json", req)
                args = mock.Mock(request=root / "approval.json", repository="unused", results=incoming,
                                 output=root / "bundle", cluster_status="succeeded")
                original = CONTROL.atomic_bytes

                def write(path, data, *, args=args, failed=failed, original=original):
                    if Path(path) == args.output / failed:
                        raise OSError("simulated")
                    return original(path, data)

                with mock.patch.object(CONTROL, "verify_local_control"), mock.patch.dict(os.environ, {}, clear=True), \
                        mock.patch.object(CONTROL, "atomic_bytes", side_effect=write), self.assertRaises(CONTROL.Rejected):
                    CONTROL.report(args)
                result = CONTROL.validate_bundle(args.output, req, "failure")
                self.assertEqual(result["status"], "failed")
                self.assertIn(failed, result["delivery"]["missing"])
                code = ("output_delivery_failed_" +
                        failed.replace(".", "_") if failed in CONTROL.REPORT_OUTPUTS else "partial_raw_delivery_failed")
                self.assertIn(code, result["errors"])

    def test_json_failure_before_and_after_rename_rolls_back(self):
        for phase in ("initial", "success_after_rename", "success_readback"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req = request()
                incoming = root / "incoming"
                incoming.mkdir()
                complete_directory(incoming, req)
                CONTROL.write_json(root / "approval.json", req)
                args = mock.Mock(request=root / "approval.json", repository="unused", results=incoming,
                                 output=root / "bundle", cluster_status="succeeded")
                original, original_read = CONTROL.atomic_bytes, CONTROL.bounded_read
                injected = []
                summary = root / "step-summary"

                def write(path, data, *, injected=injected, phase=phase, original=original):
                    if Path(path).name == "report.json" and not injected and phase != "success_readback":
                        result = CONTROL.parse_json(data)
                        if phase == "initial" or result["status"] == "succeeded":
                            injected.append(True)
                            if phase == "success_after_rename":
                                original(path, data)
                            raise OSError("simulated")
                    return original(path, data)

                def reading(parent, name, limit=CONTROL.MAX_JSON, *, original_read=original_read, phase=phase,
                            injected=injected):
                    data = original_read(parent, name, limit)
                    if name == "report.json" and phase == "success_readback" and not injected and \
                            CONTROL.parse_json(data)["status"] == "succeeded":
                        injected.append(True)
                        return b"{}"
                    return data

                with mock.patch.object(CONTROL, "verify_local_control"), \
                        mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}, clear=True), \
                        mock.patch.object(CONTROL, "atomic_bytes", side_effect=write), \
                        mock.patch.object(CONTROL, "bounded_read", side_effect=reading), self.assertRaises(CONTROL.Rejected):
                    CONTROL.report(args)
                self.assertTrue(injected)
                result = CONTROL.validate_bundle(args.output, req, "failure")
                self.assertEqual(result["status"], "failed")
                self.assertTrue(summary.read_bytes().endswith(CONTROL.render_summary(result).encode()))

    def test_step_summary_write_and_readback_failures_are_failed(self):
        for fault in ("write", "readback"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req = request()
                incoming = root / "incoming"
                incoming.mkdir()
                complete_directory(incoming, req)
                CONTROL.write_json(root / "approval.json", req)
                summary = root / "step-summary"
                args = mock.Mock(request=root / "approval.json", repository="unused", results=incoming,
                                 output=root / "bundle", cluster_status="succeeded")
                original_open, original_read = open, CONTROL.bounded_read

                def opening(path, *args, summary=summary, fault=fault, original_open=original_open, **kwargs):
                    if Path(path) == summary and fault == "write":
                        raise OSError("simulated")
                    return original_open(path, *args, **kwargs)

                def reading(parent, name, limit=CONTROL.MAX_JSON, *, summary=summary, fault=fault,
                            original_read=original_read):
                    return b"corrupted" if name == summary.name and fault == "readback" else original_read(
                        parent, name, limit)

                with mock.patch.object(CONTROL, "verify_local_control"), \
                        mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}, clear=True), \
                        mock.patch("builtins.open", side_effect=opening), \
                        mock.patch.object(CONTROL, "bounded_read", side_effect=reading), self.assertRaises(CONTROL.Rejected):
                    CONTROL.report(args)
                result = CONTROL.validate_bundle(args.output, req, "failure")
                self.assertIn("step_summary_delivery_failed", result["errors"])

    def test_final_snapshot_failure_corrects_step_summary_and_bundle(self):
        for fault in ("output", "raw", "summary"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req = request()
                incoming = root / "incoming"
                incoming.mkdir()
                complete_directory(incoming, req)
                CONTROL.write_json(root / "approval.json", req)
                summary = root / "step-summary"
                args = mock.Mock(request=root / "approval.json", repository="unused", results=incoming,
                                 output=root / "bundle", cluster_status="succeeded")
                target = (args.output / "comparison.csv" if fault == "output" else args.output /
                          min(CONTROL.raw_names()) if fault == "raw" else summary)
                original, reads = CONTROL.bounded_read, []

                def reading(parent, name, limit=CONTROL.MAX_JSON, *, target=target, reads=reads, original=original):
                    if Path(parent) / name == target:
                        reads.append(True)
                        if len(reads) == 2:
                            raise OSError("simulated final readback")
                    return original(parent, name, limit)

                with mock.patch.object(CONTROL, "verify_local_control"), \
                        mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}, clear=True), \
                        mock.patch.object(CONTROL, "bounded_read", side_effect=reading), self.assertRaises(CONTROL.Rejected):
                    CONTROL.report(args)
                self.assertGreaterEqual(len(reads), 2)
                result = CONTROL.validate_bundle(args.output, req, "failure")
                self.assertEqual(result["status"], "failed")
                self.assertTrue(summary.read_bytes().endswith(CONTROL.render_summary(result).encode()))

    def test_success_json_is_last_after_nonjson_raw_and_summary_readback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            incoming = root / "incoming"
            incoming.mkdir()
            complete_directory(incoming, req)
            CONTROL.write_json(root / "approval.json", req)
            summary = root / "step-summary"
            args = mock.Mock(request=root / "approval.json", repository="unused", results=incoming,
                             output=root / "bundle", cluster_status="succeeded")
            original, writes = CONTROL.atomic_bytes, []

            def writing(path, data):
                writes.append(Path(path).name)
                if Path(path).name == "report.json" and CONTROL.parse_json(data)["status"] == "succeeded":
                    self.assertEqual({path.name
                                      for path in args.output.iterdir()},
                                     CONTROL.REPORT_OUTPUTS | set(CONTROL.raw_names()) | {"report.json"})
                    self.assertTrue(summary.read_bytes())
                return original(path, data)

            with mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}, clear=True), \
                    mock.patch.object(CONTROL, "atomic_bytes", side_effect=writing):
                CONTROL.report(args)
            self.assertEqual(writes[-1], "report.json")
            CONTROL.validate_bundle(args.output, req, "success")
            for outcome in ("failure", "cancelled", "skipped"):
                with self.assertRaisesRegex(CONTROL.Rejected, "requires_compare_success"):
                    CONTROL.validate_bundle(args.output, req, outcome)

    def test_partial_failed_bundle_allowed_but_cannot_be_retagged_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            name = next(iter(CONTROL.raw_names()))
            bundle = report_fixture(root, req, missing=name)
            result = CONTROL.validate_bundle(bundle, req, "failure")
            self.assertIn(name, result["delivery"]["missing"])
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.validate_bundle(bundle, req, "success")
            result.update(status="succeeded", errors=[])
            CONTROL.write_json(bundle / "report.json", result)
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.validate_bundle(bundle, req, "success")

    def test_bundle_tampering_and_undeclared_private_log_rejected(self):
        for mutation in ("raw", "csv", "metadata", "private-log"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req = request()
                bundle = report_fixture(root, req, succeeded=True)
                if mutation in {"raw", "csv"}:
                    name = next(iter(CONTROL.raw_names())) if mutation == "raw" else "comparison.csv"
                    CONTROL.atomic_bytes(bundle / name, b"tampered")
                elif mutation == "metadata":
                    result = CONTROL.load_json(bundle / "report.json")
                    result["private_log_metadata"][0]["body"] = "private-output"
                    CONTROL.write_json(bundle / "report.json", result)
                else:
                    CONTROL.atomic_bytes(bundle / "OLD.build.log", b"private-output")
                with self.assertRaises(CONTROL.Rejected):
                    CONTROL.validate_bundle(bundle, req, "success")

    def test_staging_not_started_still_delivers_failed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            CONTROL.write_json(root / "approval.json", req)
            args = mock.Mock(request=root / "approval.json", repository="unused", results=root / "absent",
                             output=root / "bundle", cluster_status="failed")
            with mock.patch.object(CONTROL, "verify_local_control"), mock.patch.dict(os.environ, {}, clear=True), \
                    self.assertRaises(CONTROL.Rejected):
                CONTROL.report(args)
            result = CONTROL.validate_bundle(args.output, req, "failure")
            self.assertEqual(set(result["delivery"]["files"]), CONTROL.REPORT_OUTPUTS)
            self.assertEqual(result["status"], "failed")


class Request721Tests(unittest.TestCase):

    def setUp(self):
        self.api = CONTROL.GitHub("owner/repo", "test-token-not-real")
        self.req = request()
        self.req["pr_number"] = 1
        self.control = b"trusted-controller-fixture"
        self.req["controller_sha256"] = CONTROL.digest(self.control)
        self.req["request_id"] = CONTROL.seal_request(self.req)
        self.run = {
            "id": 123, "workflow_id": 77, "run_number": 10, "run_attempt": 1, "repository": {"full_name": "owner/repo"},
            "head_repository": {"full_name": "owner/repo"}, "head_branch": "main", "path": CONTROL.WORKFLOW, "event":
            "workflow_dispatch", "head_sha": self.req["control_sha"], "created_at": "2026-12-01T00:00:00Z"
        }

    def artifact(self, run, identifier=1001, attempt=1, report=False):
        prefix = "model-op-report" if report else "model-op-request"
        return {
            "id": identifier, "name": f"{prefix}-{run['id']}-{attempt}", "expired": False, "workflow_run":
            {"id": run["id"], "head_branch": "main", "head_sha": run["head_sha"]}, "created_at": "2026-12-01T00:00:02Z"
        }

    def jobs(self, run, attempt=1):
        steps = [{"name": "Resolve immutable approval", "number": 2, "status": "completed", "conclusion": "success"}, {
            "name": "Upload frozen request", "number": 3, "status": "completed", "conclusion": "success", "started_at":
            "2026-12-01T00:00:01Z", "completed_at": "2026-12-01T00:00:03Z"
        }]
        return [{
            "id": 3001, "name": "resolve", "run_id": run["id"], "run_attempt": attempt, "head_sha": run["head_sha"],
            "status": "completed", "conclusion": "success", "steps": steps
        }]

    def test_newer_run_number_same_head_no_report_blocks_cross_entrypoint(self):
        for current_event, newer_event in (("workflow_dispatch", "issue_comment"), ("issue_comment",
                                                                                    "workflow_dispatch")):
            with self.subTest(current=current_event, newer=newer_event):
                current = {**self.run, "event": current_event}
                approved = {**self.req, "event_name": current_event}
                if current_event == "issue_comment":
                    approved.update(comment_id=7, approval_body="@ppu-regression " + approved["head_sha"])
                approved["request_id"] = CONTROL.seal_request(approved)
                newer = {**self.run, "id": 122, "run_number": 11, "event": newer_event, "conclusion": "failure"}
                frozen = {**self.req, "run_id": "122", "event_name": newer_event}
                if newer_event == "issue_comment":
                    frozen.update(comment_id=8, approval_body="@ppu-regression " + frozen["head_sha"])
                frozen["request_id"] = CONTROL.seal_request(frozen)

                def pages(endpoint, key=None, *, newer=newer, current=current):
                    if key == "workflow_runs":
                        return [newer, current]
                    if key == "artifacts":
                        return [self.artifact(newer)]
                    return self.jobs(newer)

                with mock.patch.object(self.api, "pages", side_effect=pages), \
                        mock.patch.object(self.api, "download_request", return_value=frozen), \
                        mock.patch.object(self.api, "ancestor", return_value=True), mock.patch.object(self.api, "main", return_value="c" * 40), \
                        mock.patch.object(CONTROL, "git_file", return_value=self.control), \
                        self.assertRaisesRegex(CONTROL.Rejected, "stale_report_newer_frozen_request"):
                    CONTROL.latest_request(self.api, approved, "unused", current)

    def test_missing_newer_manual_evidence_blocks_unless_explicitly_skipped(self):
        newer = {**self.run, "id": 124, "run_number": 11}
        for skipped in (False, True):
            with self.subTest(skipped=skipped), mock.patch.object(self.api, "pages", return_value=[newer, self.run]), \
                    mock.patch.object(CONTROL, "frozen_requests", return_value={}), \
                    mock.patch.object(CONTROL, "explicitly_skipped", return_value=skipped):
                if skipped:
                    CONTROL.latest_request(self.api, self.req, "unused", self.run)
                else:
                    with self.assertRaisesRegex(CONTROL.Rejected, "evidence_missing"):
                        CONTROL.latest_request(self.api, self.req, "unused", self.run)

    def test_newer_frozen_cancellation_or_permission_revocation_never_restores_old_request(self):
        newer = {**self.run, "id": 124, "run_number": 11, "conclusion": "cancelled"}
        for fault in ("cancelled", "permission_revoked", "archive_unavailable"):
            with self.subTest(fault=fault), mock.patch.object(self.api, "pages", return_value=[newer, self.run]), \
                    mock.patch.object(CONTROL, "frozen_requests") as frozen, \
                    mock.patch.object(self.api, "permission", side_effect=CONTROL.Rejected("unauthorized_actor")) as permission:
                frozen.return_value = {1: ({**self.req, "run_id": "124"}, 2001)}
                if fault == "archive_unavailable":
                    frozen.side_effect = CONTROL.Rejected("request_download_failed_new_request_required")
                with self.assertRaises(CONTROL.Rejected):
                    CONTROL.latest_request(self.api, self.req, "unused", self.run)
                permission.assert_not_called()

    def test_same_run_attempt_not_run_id_or_updated_at_orders_reruns(self):
        rerun = {**self.run, "run_attempt": 2, "updated_at": "2020-01-01T00:00:00Z"}
        with mock.patch.object(self.api, "pages",
                               return_value=[rerun]), self.assertRaisesRegex(CONTROL.Rejected, "newer_attempt"):
            CONTROL.latest_request(self.api, self.req, "unused", self.run)

    def test_artifact_identity_expiry_tamper_and_untrusted_upload(self):
        for fault in ("expired", "name", "run", "request", "upload"):
            with self.subTest(fault=fault):
                artifact = self.artifact(self.run)
                frozen = copy.deepcopy(self.req)
                jobs = self.jobs(self.run)
                if fault == "expired":
                    artifact["expired"] = True
                elif fault == "name":
                    artifact["name"] = "model-op-request-123-01"
                elif fault == "run":
                    artifact["workflow_run"]["id"] = 124
                elif fault == "request":
                    frozen["head_sha"] = "f" * 40
                else:
                    jobs[0]["steps"][1]["conclusion"] = "failure"
                with mock.patch.object(self.api, "pages", return_value=jobs), \
                        mock.patch.object(self.api, "download_request", return_value=frozen), self.assertRaises(CONTROL.Rejected):
                    CONTROL.frozen_requests(self.api, self.run, "unused", [artifact])

    def test_failed_jobs_old_attempt_rejected_new_freeze_continues(self):
        with mock.patch.dict(os.environ, {"GITHUB_RUN_ATTEMPT": "2"}, clear=True):
            with self.assertRaisesRegex(CONTROL.Rejected, "Re-run all jobs"):
                CONTROL.check_binding(mock.Mock(freeze_attempt="1", artifact_id="1001"))
            CONTROL.check_binding(mock.Mock(freeze_attempt="2", artifact_id="2001"))
            for value in ("", "0", "01", "1001,2001", "bad"):
                with self.assertRaises(CONTROL.Rejected):
                    CONTROL.check_binding(mock.Mock(freeze_attempt="2", artifact_id=value))
        req = {**self.req, "run_attempt": "2"}
        req["request_id"] = CONTROL.seal_request(req)
        with mock.patch.dict(os.environ,
                             {"GITHUB_RUN_ATTEMPT": "2", "GITHUB_RUN_ID": "123", "GITHUB_REPOSITORY": "owner/repo"},
                             clear=True):
            with self.assertRaisesRegex(CONTROL.Rejected, "Re-run all jobs"):
                CONTROL.current_request(self.req)
            CONTROL.current_request(req)

    def test_manual_explicit_pr_always_bound_even_for_main_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            event = {
                "repository": {"full_name": "owner/repo"}, "inputs":
                {"base_sha": "a" * 40, "head_sha": "b" * 40, "pr_number": "1"}
            }
            CONTROL.write_json(root / "event.json", event)
            env = {
                "MODEL_OP_PERF_ENABLED": "true", "MODEL_OP_DEPLOYMENT_CONFIRMED": "true", "MODEL_OP_IMAGE":
                self.req["image"], "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN": "test-token-not-real",
                "GITHUB_EVENT_PATH": str(root / "event.json"), "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_WORKFLOW_SHA": "c" * 40, "GITHUB_REF": "refs/heads/main", "GITHUB_ACTOR": "maintainer",
                "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2", "GITHUB_OUTPUT": str(root / "outputs")
            }
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(CONTROL.GitHub, "main", return_value="c" * 40), \
                    mock.patch.object(CONTROL.GitHub, "permission", return_value=1), mock.patch.object(CONTROL.GitHub, "ancestor", return_value=True), \
                    mock.patch.object(CONTROL.GitHub, "trusted_pr") as pr, mock.patch.object(CONTROL, "git", return_value=b"archive"), \
                    mock.patch.object(CONTROL, "suite_snapshot", return_value=[]), mock.patch.object(CONTROL, "git_file", return_value=b"fixture"):
                CONTROL.resolve(mock.Mock(repository="unused", output=root / "request.json"))
            pr.assert_called_once_with(1, "b" * 40)
            self.assertEqual(CONTROL.load_json(root / "request.json")["pr_number"], 1)
            self.assertIn("freeze_attempt=2", (root / "outputs").read_text())
        for value in ("01", "0", "-1", " 1", "1 ", True, 1):
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.manual_pr(value)

    def test_full_pagination_and_failures_never_return_partial_results(self):
        page = [{"id": number} for number in range(1, 101)]
        with mock.patch.object(self.api, "call", side_effect=[page, [{"id": 101}]]):
            self.assertEqual(len(self.api.pages("/issues/1/comments")), 101)
        for second in (CONTROL.Rejected("github_api_failed"), [{"id": 1}]):
            with mock.patch.object(self.api, "call", side_effect=[page, second]), self.assertRaises(CONTROL.Rejected):
                self.api.pages("/issues/1/comments")
        # HTTP 层错误带出状态码（不含 URL/响应体），与纯网络失败区分。
        refused = CONTROL.urllib.error.HTTPError("https://api.github.com/x", 403, "Forbidden", {}, None)
        with mock.patch.object(CONTROL.urllib.request, "build_opener") as opener, \
                self.assertRaisesRegex(CONTROL.Rejected, "^github_api_http_403$"):
            opener.return_value.open.side_effect = refused
            self.api.call("/issues/1/comments", "POST", {"body": "x"})
        # 有响应体时附带 GitHub 的 message（仅小写字母、数字、下划线）。
        refused = CONTROL.urllib.error.HTTPError("https://api.github.com/x", 403, "Forbidden", {},
                                                 io.BytesIO(b'{"message": "Resource not accessible by integration"}'))
        with mock.patch.object(CONTROL.urllib.request, "build_opener") as opener, \
                self.assertRaisesRegex(CONTROL.Rejected, "^github_api_http_403_resource_not_accessible_by_integration$"):
            opener.return_value.open.side_effect = refused
            self.api.call("/issues/1/comments", "POST", {"body": "x"})
        self.assertEqual(
            CONTROL.api_rejection(
                CONTROL.urllib.error.HTTPError("https://api.github.com/x", 403, "Forbidden", {},
                                               io.BytesIO(b"not json"))), "github_api_http_403")
        with mock.patch.object(self.api, "call", return_value={"total_count": 2, "artifacts": [{"id": 1}]}), \
                self.assertRaisesRegex(CONTROL.Rejected, "pagination_incomplete"):
            self.api.pages("/actions/runs/123/artifacts", "artifacts")
        with mock.patch.object(self.api, "call", return_value={"total_count": 1000, "workflow_runs": page}), \
                self.assertRaises(CONTROL.Rejected):
            self.api.pages("/actions/workflows/77/runs", "workflow_runs")
        with mock.patch.object(
                self.api, "call", side_effect=[[{"id": start + i}
                                                for i in range(1, 101)]
                                               for start in range(0, 1000, 100)]), self.assertRaises(CONTROL.Rejected):
            self.api.pages("/issues/1/comments")

    def test_new_approved_comment_blocks_manual_with_permission_and_identity_checks(self):
        comment = {
            "id": 8, "body": "@ppu-regression " + self.req["head_sha"], "created_at": "2026-12-01T00:00:05Z",
            "updated_at": "2026-12-01T00:00:05Z", "user": {"id": 2, "login": "maintainer"}, "issue_url":
            "https://api.github.com/repos/owner/repo/issues/1"
        }
        with mock.patch.object(self.api, "pages", return_value=[comment]), mock.patch.object(self.api, "permission", return_value=2), \
                mock.patch.object(self.api, "trusted_pr"), self.assertRaisesRegex(CONTROL.Rejected, "unfrozen_approval"):
            CONTROL.approval_comments(self.api, self.req, self.run)
        with mock.patch.object(self.api, "pages", return_value=[{**comment, "updated_at": "2026-12-01T00:00:06Z"}]), \
                mock.patch.object(self.api, "permission") as permission:
            CONTROL.approval_comments(self.api, self.req, self.run)
            permission.assert_not_called()

    def test_all_jobs_new_freeze_and_exact_artifact_ids_accept_without_old_attempt_fallback(self):
        run = {**self.run, "run_attempt": 2}
        req = {**self.req, "run_attempt": "2"}
        req["request_id"] = CONTROL.seal_request(req)
        old = self.artifact(run)
        old["expired"] = True
        artifacts = [old, self.artifact(run, 2001, 2), self.artifact(run, 2002, 2, report=True)]
        compare_job = {**self.jobs(run, 2)[0], "id": 3002, "name": "compare", "conclusion": "failure"}
        compare_job["steps"] = [
            {**compare_job["steps"][1], "name": "Upload CPU regenerated report and valid partial raw records"}
        ]
        env = {
            "GITHUB_WORKFLOW_REF": "owner/repo/" + CONTROL.WORKFLOW + "@refs/heads/main", "GITHUB_WORKFLOW_SHA":
            req["control_sha"], "REQUEST_ARTIFACT_ID": "2001", "REPORT_ARTIFACT_ID": "2002"
        }

        def pages(endpoint, key=None):
            return artifacts if key == "artifacts" else self.jobs(run, 2) + [compare_job]

        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(self.api, "call", return_value=run), \
                mock.patch.object(self.api, "pages", side_effect=pages), \
                mock.patch.object(self.api, "download_request", return_value=req) as download, \
                mock.patch.object(self.api, "main", return_value="c" * 40), mock.patch.object(self.api, "ancestor", return_value=True), \
                mock.patch.object(CONTROL, "git_file", return_value=self.control):
            self.assertEqual(CONTROL.current_run_evidence(self.api, req, "unused"), run)
            download.assert_called_once_with(2001)
            os.environ["REQUEST_ARTIFACT_ID"] = "1001"
            with self.assertRaisesRegex(CONTROL.Rejected, "artifact_binding"):
                CONTROL.current_run_evidence(self.api, req, "unused")
            os.environ["REQUEST_ARTIFACT_ID"] = "2001"
            os.environ["REPORT_ARTIFACT_ID"] = "9999"
            with self.assertRaisesRegex(CONTROL.Rejected, "report_artifact_missing"):
                CONTROL.current_run_evidence(self.api, req, "unused")

    def test_failed_partial_can_publish_and_ambiguous_post_is_only_read_back(self):
        for method in ("POST", "PATCH", "ambiguous-POST"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                bundle = report_fixture(root, self.req, missing=next(iter(CONTROL.raw_names())))
                args = mock.Mock(request=root / "approval.json", repository="unused", report=bundle,
                                 compare_result="failure")
                saved = {
                    "id": 5, "body": "<!-- model-op-perf:pr=1;run=123;attempt=1 -->", "issue_url":
                    "https://api.github.com/repos/owner/repo/issues/1", "user":
                    {"type": "Bot", "login": "github-actions[bot]"}
                }
                comments = [saved] if method == "PATCH" else []
                writes = []

                def call(endpoint, verb="GET", body=None, *, writes=writes, saved=saved, method=method):
                    if verb != "GET":
                        writes.append(verb)
                        saved["body"] = body["body"]
                        if method == "ambiguous-POST":
                            raise CONTROL.Rejected("github_api_failed")
                    return copy.deepcopy(saved)

                env = {
                    "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN":
                    "test-token-not-real"
                }
                with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(CONTROL, "verify_local_control"), \
                        mock.patch.object(CONTROL, "revalidate_request"), mock.patch.object(CONTROL, "current_run_evidence", return_value=self.run), \
                        mock.patch.object(CONTROL, "latest_request") as latest, \
                        mock.patch.object(CONTROL, "approval_comments", return_value=comments), \
                        mock.patch.object(CONTROL.GitHub, "pages", side_effect=lambda *args, saved=saved: [copy.deepcopy(saved)]), \
                        mock.patch.object(CONTROL.GitHub, "call", side_effect=call) as api:
                    CONTROL.publish(args)
                    self.assertEqual(latest.call_count, 2)
                    self.assertEqual(writes, ["PATCH" if method == "PATCH" else "POST"])
                    self.assertEqual(api.call_args.args, ("/issues/comments/5", ))
                    self.assertIn("结果：失败", saved["body"])

    def test_final_latest_check_and_comment_get_readback_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            bundle = report_fixture(root, self.req)
            args = mock.Mock(request=root / "approval.json", repository="unused", report=bundle,
                             compare_result="failure")
            env = {
                "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN":
                "test-token-not-real"
            }
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL, "revalidate_request"), mock.patch.object(CONTROL, "current_run_evidence", return_value=self.run), \
                    mock.patch.object(CONTROL, "latest_request", side_effect=[None, CONTROL.Rejected("stale_report_newer_frozen_request")]), \
                    mock.patch.object(CONTROL, "approval_comments", return_value=[]), mock.patch.object(CONTROL.GitHub, "call") as api, \
                    self.assertRaisesRegex(CONTROL.Rejected, "newer_frozen_request"):
                CONTROL.publish(args)
            api.assert_not_called()
        with mock.patch.object(self.api, "call", return_value={"id": 5, "body": "wrong"}), \
                self.assertRaisesRegex(CONTROL.Rejected, "readback_failed"):
            CONTROL.comment_readback(self.api, {"id": 5}, 1, "expected")

    def zip_request(self, names=("request.json", ), body=None, symlink=False):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                if symlink:
                    info.external_attr = 0o120777 << 16
                archive.writestr(info, CONTROL.canonical(self.req) if body is None else body)
        return buffer.getvalue()

    def test_request_zip_only_exact_member_bounded_and_sealed(self):
        self.assertEqual(CONTROL.read_request_zip(self.zip_request()), self.req)
        for names in (("../request.json", ), ("/request.json", ), ("nested/request.json", ),
                      ("request.json", "extra.json"), ("request.json", "request.json")):
            with self.subTest(names=names), self.assertRaises(CONTROL.Rejected):
                CONTROL.read_request_zip(self.zip_request(names))
        for data in (self.zip_request(symlink=True), self.zip_request(body=b"x" * (CONTROL.MAX_JSON + 1)),
                     self.zip_request(body=CONTROL.canonical({**self.req, "actor_id": 2})), b"not-zip",
                     b"x" * (CONTROL.MAX_REQUEST_ZIP + 1)):
            with self.assertRaises(CONTROL.Rejected):
                CONTROL.read_request_zip(data)

    def test_signed_download_never_forwards_github_token_or_follows_another_redirect(self):
        signed = "https://fixture.blob.core.windows.net/request.zip?sig=fixture"
        first, second, response = mock.Mock(), mock.Mock(), mock.MagicMock(status=200)
        first.open.side_effect = urllib.error.HTTPError("https://api.github.com", 302, "found", {"Location": signed},
                                                        io.BytesIO())
        response.__enter__.return_value = response
        response.geturl.return_value = signed
        response.read.return_value = self.zip_request()
        second.open.return_value = response
        with mock.patch.object(CONTROL.urllib.request, "build_opener", side_effect=[first, second]):
            self.assertEqual(self.api.download_request(1001), self.req)
        self.assertEqual(first.open.call_args.args[0].get_header("Authorization"), "Bearer test-token-not-real")
        headers = dict(second.open.call_args.args[0].header_items())
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("test-token-not-real", str(headers))
        response.read.assert_called_once_with(CONTROL.MAX_REQUEST_ZIP + 1)
        with self.assertRaises(CONTROL.Rejected):
            CONTROL.NoRedirect().redirect_request(None, None, 302, "found", {}, "https://elsewhere.example")

    def test_untrusted_signed_url_and_expired_archive_fail_before_second_hop(self):
        for code, signed in ((410, ""), (302, "http://fixture.blob.core.windows.net/request.zip"),
                             (302, "https://attacker.example/request.zip"),
                             (302, "https://user:pass@fixture.blob.core.windows.net/request.zip")):
            with self.subTest(code=code, signed=signed):
                first = mock.Mock()
                first.open.side_effect = urllib.error.HTTPError("https://api.github.com", code, "failed",
                                                                {"Location": signed}, io.BytesIO())
                with mock.patch.object(CONTROL.urllib.request, "build_opener", return_value=first) as opener, \
                        self.assertRaises(CONTROL.Rejected):
                    self.api.download_request(1001)
                self.assertEqual(opener.call_count, 1)


class PushDebugTests(unittest.TestCase):
    IMAGE = "registry.example/ppu@sha256:" + "d" * 64

    def write_event(self, root, before="a" * 40, after="b" * 40, ref="refs/heads/" + CONTROL.DEBUG_BRANCH,
                    commit_id=None, sender=None):
        event = {
            "repository": {"full_name": "owner/repo"}, "ref": ref, "before": before, "after": after, "forced": False,
            "deleted": False, "head_commit": {"id": after if commit_id is None else commit_id}, "sender":
            {"login": "maintainer", "id": 7} if sender is None else sender
        }
        CONTROL.write_json(root / "event.json", event)
        return root / "event.json"

    def environment(self, event_path, ref="refs/heads/" + CONTROL.DEBUG_BRANCH):
        return {
            "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN": "test-token-not-real", "GITHUB_EVENT_PATH": str(event_path),
            "GITHUB_EVENT_NAME": "push", "GITHUB_WORKFLOW_SHA": "b" * 40, "GITHUB_REF": ref, "GITHUB_ACTOR":
            "maintainer", "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": "unused",
            "MODEL_OP_IMAGE": self.IMAGE
        }

    def test_push_request_accepted_and_resolved_without_deployment_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            event_path = self.write_event(root)
            # push 调试路径不设置 MODEL_OP_PERF_ENABLED / MODEL_OP_DEPLOYMENT_CONFIRMED，
            # 也不调用协作者 REST 权限接口（身份取事件 sender）。
            with mock.patch.dict(os.environ, self.environment(event_path), clear=True), \
                    mock.patch.object(CONTROL.GitHub, "permission", return_value=1) as permission, \
                    mock.patch.object(CONTROL, "git", return_value=b"") as git, \
                    mock.patch.object(CONTROL, "suite_snapshot", return_value=[]) as snapshot, \
                    mock.patch.object(CONTROL, "git_file", return_value=b"fixture"):
                CONTROL.resolve(mock.Mock(repository="unused", output=root / "request.json"))
            permission.assert_not_called()
            snapshot.assert_called_once_with("unused", "a" * 40)
            self.assertIn(("unused", "merge-base", "--is-ancestor", "a" * 40, "b" * 40),
                          [call.args for call in git.call_args_list])
            request = CONTROL.load_json(root / "request.json")
            self.assertEqual(request["event_name"], "push")
            self.assertEqual((request["actor"], request["actor_id"]), ("maintainer", 7))
            self.assertIsNone(request["pr_number"])
            self.assertIsNone(request["comment_id"])
            self.assertIsNone(request["approval_body"])
            self.assertEqual((request["base_sha"], request["head_sha"], request["control_sha"]),
                             ("a" * 40, "b" * 40, "b" * 40))
            self.assertEqual(request["image"], self.IMAGE)

    def test_push_first_push_foreign_ref_and_head_mismatch_rejected(self):
        cases = (("first_push", "push_base_unknown_second_push_required",
                  {"before":
                   "0" * 40}), ("foreign_ref", "push_debug_branch_only", {"ref": "refs/heads/main", "env_ref": True}),
                 ("head_mismatch", "push_head_commit_changed",
                  {"commit_id": "e" * 40}), ("push_head_unchanged", "push_head_unchanged", {"after": "a" * 40}),
                 ("sender_mismatch", "push_sender_protocol", {"sender": {"login": "someone-else", "id": 7}}))
        for name, code, overrides in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                event_path = self.write_event(root, **{k: v for k, v in overrides.items() if k != "env_ref"})
                env = self.environment(event_path, ref="refs/heads/main" if overrides.get("env_ref") else None) \
                    if overrides.get("env_ref") else self.environment(event_path)
                with mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(CONTROL.GitHub, "permission", return_value=1), \
                        mock.patch.object(CONTROL, "git", return_value=b""), \
                        mock.patch.object(CONTROL, "suite_snapshot", return_value=[]), \
                        mock.patch.object(CONTROL, "git_file", return_value=b"fixture"), \
                        self.assertRaisesRegex(CONTROL.Rejected, code):
                    CONTROL.resolve(mock.Mock(repository="unused", output=root / "request.json"))

    def test_push_requires_ancestor_merge_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            event_path = self.write_event(root)

            def failing_git(repository, *arguments):
                if arguments[:2] == ("merge-base", "--is-ancestor"):
                    raise CONTROL.Rejected("git_read_failed")
                return b""

            with mock.patch.dict(os.environ, self.environment(event_path), clear=True), \
                    mock.patch.object(CONTROL.GitHub, "permission", return_value=1), \
                    mock.patch.object(CONTROL, "git", side_effect=failing_git), \
                    mock.patch.object(CONTROL, "suite_snapshot", return_value=[]), \
                    mock.patch.object(CONTROL, "git_file", return_value=b"fixture"), \
                    self.assertRaisesRegex(CONTROL.Rejected, "git_read_failed"):
                CONTROL.resolve(mock.Mock(repository="unused", output=root / "request.json"))

    def test_publish_push_result_skips_github_entirely(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            req["event_name"] = "push"
            req["request_id"] = CONTROL.seal_request(req)
            bundle = report_fixture(root, req, succeeded=True)
            args = mock.Mock(request=root / "approval.json", repository="unused", report=bundle,
                             compare_result="success")
            env = {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "owner/repo"}
            # 无 GH_TOKEN：push 早退在构造 GitHub 客户端之前，任何 API 调用都会失败。
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL.GitHub, "call") as api:
                CONTROL.publish(args)
                api.assert_not_called()

    def debug_publish(self, root, req, pulls):
        req["event_name"] = "push"
        req["request_id"] = CONTROL.seal_request(req)
        root.mkdir(parents=True, exist_ok=True)
        bundle = report_fixture(root, req, succeeded=True)
        args = mock.Mock(request=root / "approval.json", repository="unused", report=bundle, compare_result="success")
        env = {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "owner/repo", "GH_TOKEN": "t"}
        calls = []

        def call(endpoint, method="GET", body=None):
            calls.append((method, endpoint, body))
            if endpoint.startswith("/pulls?"):
                return pulls
            if method == "POST":
                return {"id": 900, "body": body["body"]}
            return []

        return args, env, calls, call

    def test_publish_push_result_comments_on_matching_debug_pull_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            pulls = [{
                "number": 7, "id": 1, "head": {"ref": CONTROL.DEBUG_BRANCH, "sha": req["head_sha"]}, "base":
                {"ref": "main"}
            }]
            args, env, calls, call = self.debug_publish(root, req, pulls)
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL.GitHub, "call", side_effect=call), \
                    mock.patch.object(CONTROL, "comment_readback") as readback:
                CONTROL.publish(args)
            writes = [c for c in calls if c[0] != "GET"]
            self.assertEqual([(c[0], c[1]) for c in writes], [("POST", "/issues/7/comments")])
            body = writes[0][2]["body"]
            self.assertTrue(body.startswith("<!-- model-op-perf:pr=7;run=123;attempt=1 -->\n> push 调试路径结果"))
            self.assertIn("## PPU model_op 性能对比", body)
            self.assertEqual(readback.call_args[0][2], 7)

    def test_publish_push_without_debug_pr_skips_and_head_mismatch_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            # 无 open PR：只查询，不写评论。
            args, env, calls, call = self.debug_publish(root / "a", request(), [])
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL.GitHub, "call", side_effect=call):
                CONTROL.publish(args)
            self.assertEqual([c[0] for c in calls], ["GET"])
            # PR head 已前移到其它 SHA：fail-closed，留给更新的 run 发布。
            stale = request()
            pulls = [{
                "number": 7, "id": 1, "head": {"ref": CONTROL.DEBUG_BRANCH, "sha": "1" * 40}, "base": {"ref": "main"}
            }]
            args, env, calls, call = self.debug_publish(root / "b", stale, pulls)
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL.GitHub, "call", side_effect=call):
                with self.assertRaisesRegex(CONTROL.Rejected, "debug_pull_request_head_mismatch"):
                    CONTROL.publish(args)
            self.assertEqual([c[0] for c in calls], ["GET"])

    def test_publish_push_rejected_comment_write_reports_underlying_code_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req = request()
            pulls = [{
                "number": 7, "id": 1, "head": {"ref": CONTROL.DEBUG_BRANCH, "sha": req["head_sha"]}, "base":
                {"ref": "main"}
            }]
            args, env, calls, call = self.debug_publish(root / "a", req, pulls)
            original = call

            def refused(endpoint, method="GET", body=None):
                # 写评论被 HTTP 层拒绝；回读列表为空（评论未落地）。
                if method == "POST":
                    calls.append((method, endpoint, body))
                    raise CONTROL.Rejected("github_api_http_403")
                return original(endpoint, method, body)

            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL.GitHub, "call", side_effect=refused):
                with self.assertRaisesRegex(CONTROL.Rejected, "comment_write_ambiguous_after_github_api_http_403"):
                    CONTROL.publish(args)
            # 失败后只回读，不重试写操作。
            self.assertEqual([c[0] for c in calls].count("POST"), 1)

            # 写入已落地但响应有歧义：回读唯一命中同一正文时视为成功，不再写。
            args, env, calls, call = self.debug_publish(root / "b", req, pulls)
            original = call

            def ambiguous(endpoint, method="GET", body=None):
                calls.append((method, endpoint, body))
                if method == "POST":
                    raise CONTROL.Rejected("github_api_failed")
                if endpoint.startswith("/issues/7/comments?"):
                    # 写入前的既有评论列表为空；写请求之后的回读才命中同一正文。
                    written = [c[2]["body"] for c in calls if c[0] == "POST"]
                    if not written:
                        return []
                    return [{"id": 901, "body": written[0], "user": {"login": "github-actions[bot]", "type": "Bot"}}]
                return original(endpoint, method, body)

            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(CONTROL, "verify_local_control"), \
                    mock.patch.object(CONTROL.GitHub, "call", side_effect=ambiguous), \
                    mock.patch.object(CONTROL, "comment_readback") as readback:
                CONTROL.publish(args)
            self.assertEqual([c[0] for c in calls].count("POST"), 1)
            self.assertEqual(readback.call_args[0][1]["id"], 901)


class VendorStaticTests(unittest.TestCase):

    def setUp(self):
        self.audit = CONTROL.load_json(SUITE_ROOT / "source_audit.json")
        self.expected = {
            f"{instance}/{name}.py"
            for instance in EXPECTED_INVENTORY
            for name in ("bench", "source", "test")
        }

    def test_inventory_records_and_real_files_are_exactly_28_by_3(self):
        self.assertEqual(self.audit["schema_version"], 1)
        self.assertEqual(self.audit["vendored_instance_count"], 28)
        self.assertEqual(self.audit["vendored_file_count"], 84)
        for field in ("inventory", "vendored_instances"):
            self.assertEqual(len(self.audit[field]), 28)
            self.assertEqual(set(self.audit[field]), set(EXPECTED_INVENTORY))
        paths = [entry["path"] for entry in self.audit["files"]]
        self.assertEqual(len(paths), 84)
        self.assertEqual(set(paths), self.expected)
        self.assertEqual(set(self.audit["target_file_sha256"]), self.expected)
        # 可信CPU helper导入可能生成字节码缓存；它不是收录实例，不计入库存。
        self.assertEqual({path.name
                          for path in SUITE_ROOT.iterdir()
                          if path.is_dir() and path.name != "__pycache__"},
                         set(EXPECTED_INVENTORY) | {"licenses"})
        for instance in EXPECTED_INVENTORY:
            directory = SUITE_ROOT / instance
            with self.subTest(instance=instance):
                self.assertFalse(directory.is_symlink())
                self.assertEqual({path.name
                                  for path in directory.iterdir()
                                  if path.name != "__pycache__"}, {"source.py", "bench.py", "test.py"})
        for entry in self.audit["files"]:
            self.assertEqual(entry["source_path"], "tests/model_op/" + entry["path"])
        self.assertEqual(
            self.audit["fixed_source"], {
                "repository": "ppu_test_org/triton-perf",
                "commit": "a790a381535d6495b71433972f55d78ef5f2d33c",
                "path_prefix": "tests/model_op/",
            })
        self.assertEqual(self.audit["acceptance"]["default_instances"], list(CONTROL.INSTANCES))
        self.assertEqual(len(self.expected) - 3 * len(CONTROL.INSTANCES), 0)
        self.assertIs(self.audit["internal_additions_publication_authorized"], True)
        self.assertEqual(self.audit["acceptance"]["source_publication_gate"], "resolved")
        self.assertIs(self.audit["acceptance"]["tests_or_build_executed"], False)
        self.assertTrue(all(origin["blocks_source_publication"] is False
                            for origin in self.audit["unresolved_origins"]))

    def test_all_84_target_checksums_and_syntax_without_importing_sources(self):
        for relative in sorted(self.expected):
            with self.subTest(path=relative):
                path = SUITE_ROOT / relative
                self.assertFalse(path.is_symlink())
                self.assertTrue(path.is_file())
                expected_hash = self.audit["target_file_sha256"][relative]
                self.assertRegex(expected_hash, r"\A[0-9a-f]{64}\Z")
                data = path.read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected_hash)
                # 只解析语法；不执行顶层设备查询、decorator、Torch 或 Triton imports。
                tree = ast.parse(data, filename=str(path))
                self.assertTrue(any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body))

    def test_license_notice_authors_and_instance_header_references_exist(self):

        def references(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if re.search(r"(?:license|notice|authors)_files?$", key):
                        yield from (item if isinstance(item, list) else [item])
                    else:
                        yield from references(item)
            elif isinstance(value, list):
                for item in value:
                    yield from references(item)

        def regular_reference(path):
            self.assertTrue(path.is_file(), str(path))
            self.assertFalse(path.is_symlink(), str(path))
            self.assertGreater(path.stat().st_size, 0)

        for relative in references(self.audit):
            with self.subTest(audit_reference=relative):
                regular_reference(SUITE_ROOT / relative)
        notice = SUITE_ROOT / "NOTICE"
        regular_reference(notice)
        for relative in re.findall(r"licenses/[A-Za-z0-9_.-]+\.txt", notice.read_text(encoding="utf-8")):
            regular_reference(SUITE_ROOT / relative)
        pattern = r"(?<![\w/])(?:\.\./)+(?:licenses/[A-Za-z0-9_.-]+\.txt|LICENSE|NOTICE|source_audit\.json)\b"
        for relative in sorted(self.expected):
            path = SUITE_ROOT / relative
            for reference in re.findall(pattern, path.read_text(encoding="utf-8")):
                with self.subTest(path=relative, header_reference=reference):
                    regular_reference(path.parent / reference)

    def test_benchmark_is_not_a_package_and_is_excluded_from_distributions(self):
        repository = PATH.parents[2]
        self.assertFalse((SUITE_ROOT.parent / "__init__.py").exists())
        self.assertFalse((SUITE_ROOT / "__init__.py").exists())
        self.assertIn("prune python/benchmark", (repository / "MANIFEST.in").read_text(encoding="utf-8").splitlines())
        setup = ast.parse((repository / "setup.py").read_bytes())
        packages = next(node for node in setup.body
                        if isinstance(node, ast.FunctionDef) and node.name == "get_packages")
        calls = [
            node for node in ast.walk(packages)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "find_packages"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {item.arg: ast.literal_eval(item.value) for item in calls[0].keywords}
        self.assertEqual(keywords["where"], "python")
        self.assertEqual(set(keywords["exclude"]), {"benchmark", "benchmark.*"})


class DefaultInterfaceTests(unittest.TestCase):

    def expression(self, node, expected):
        self.assertEqual(ast.dump(node, include_attributes=False),
                         ast.dump(ast.parse(expected, mode="eval").body, include_attributes=False))

    def test_manifest_matches_controller_and_adapter_without_device_access(self):
        manifest = CONTROL.load_json(SUITE_ROOT / "ci_manifest.json")
        self.assertEqual(manifest["schema_version"], 1)
        self.assertIs(manifest["default_only"], True)
        self.assertEqual(manifest["cases"], CONTROL.DEFAULT_CASES)
        self.assertEqual(manifest["timing"], CONTROL.TIMING)
        self.assertEqual(ADAPTER.DEFAULT_INSTANCES, CONTROL.INSTANCES)
        self.assertEqual(CONTROL.ORDER, (("OLD", "NEW"), ("NEW", "OLD"), ("OLD", "NEW")))

    def test_default_source_signatures_and_adapter_launch_expressions(self):
        gemm = ast.parse((SUITE_ROOT / CONTROL.INSTANCES[0] / "source.py").read_bytes())
        kernel = next(node for node in gemm.body if isinstance(node, ast.FunctionDef) and node.name == "matmul_kernel")
        positional = [
            "a_ptr", "b_ptr", "c_ptr", "M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm",
            "stride_cn"
        ]
        constexpr = ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "ACTIVATION"]
        self.assertEqual([arg.arg for arg in kernel.args.args], positional + constexpr)
        self.assertIsNone(kernel.args.vararg)
        self.assertIsNone(kernel.args.kwarg)
        for arg in kernel.args.args[len(positional):]:
            self.expression(arg.annotation, "tl.constexpr")
        self.assertEqual(set(CONTROL.DEFAULT_CASES[CONTROL.INSTANCES[0]]["tiling"]),
                         set(constexpr) | {"num_warps", "num_stages"})
        rms = ast.parse((SUITE_ROOT / CONTROL.INSTANCES[1] / "source.py").read_bytes())
        wrapper = next(node for node in rms.body if isinstance(node, ast.FunctionDef) and node.name == "rms_norm")
        self.assertEqual([arg.arg for arg in wrapper.args.args], ["input", "weight", "eps", "num_warps", "block_size"])
        self.assertEqual([ast.literal_eval(node) for node in wrapper.args.defaults], [1e-6, 4, None])
        adapter = ast.parse((SUITE_ROOT / "bench_case.py").read_bytes())

        def builder(name):
            return next(node for node in adapter.body if isinstance(node, ast.FunctionDef) and node.name == name)

        gemm_builder = builder("_build_matmul")
        launches = [
            node for node in ast.walk(gemm_builder)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
        ]
        self.assertEqual(len(launches), 1)
        launch = launches[0]
        self.expression(launch.func.value, "source.matmul_kernel")
        self.expression(launch.func.slice, "grid")
        expected_args = ["a", "b", "output", 'test["M"]', 'test["N"]', 'test["K"]']
        self.assertEqual(len(launch.args), 9)
        for node, expected in zip(launch.args[:6], expected_args):
            self.expression(node, expected)
        for node, tensor in zip(launch.args[6:], ("a", "b", "output")):
            self.assertIsInstance(node, ast.Starred)
            self.expression(node.value, f"{tensor}.stride()")
        self.assertEqual(len(launch.keywords), 1)
        self.assertIsNone(launch.keywords[0].arg)
        self.expression(launch.keywords[0].value, "tiling")
        rms_builder = builder("_build_rms_norm")
        calls = [
            node for node in ast.walk(rms_builder)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "rms_norm"
        ]
        self.assertEqual(len(calls), 1)
        self.expression(calls[0].func, "source.rms_norm")
        self.assertEqual(len(calls[0].args), 2)
        self.expression(calls[0].args[0], "inp")
        self.expression(calls[0].args[1], "weight")
        keywords = {item.arg: item.value for item in calls[0].keywords}
        self.assertEqual(set(keywords), {"eps", "num_warps", "block_size"})
        for key, expression in {
                "eps": 'test["eps"]', "num_warps": 'tiling["num_warps"]', "block_size": 'tiling["BLOCK_SIZE"]'
        }.items():
            self.expression(keywords[key], expression)

    def test_every_builder_run_returns_its_output(self):
        # check() 用 run() 的返回值做正确性校验；调用收录 source 却不返回结果的 builder 会在首个实例上失败。
        adapter = ast.parse((SUITE_ROOT / "bench_case.py").read_bytes())
        mapping = next(node for node in adapter.body if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_BUILDERS" for target in node.targets))
        for instance, target in zip(mapping.value.keys, mapping.value.values):
            builder = next(node for node in adapter.body
                           if isinstance(node, ast.FunctionDef) and node.name == target.id)
            run = next(node for node in builder.body if isinstance(node, ast.FunctionDef) and node.name == "run")
            self.assertTrue(any(isinstance(node, ast.Return) and node.value is not None for node in ast.walk(run)),
                            ast.literal_eval(instance))

    def test_nondefault_and_changed_case_rejected_before_source_loading(self):
        instance = CONTROL.INSTANCES[0]
        defaults = copy.deepcopy(CONTROL.DEFAULT_CASES)
        case = defaults[instance]
        self.assertIs(ADAPTER.normalized_case(instance, case["test"], case["tiling"], defaults), case)
        invalid = [("unknown", case["test"], case["tiling"]),
                   ("matmul_aiu_kernel_triton_basic", case["test"], case["tiling"]),
                   (instance, {**case["test"], "M": 1024}, case["tiling"]),
                   (instance, case["test"], {**case["tiling"], "num_warps": 4})]
        with mock.patch.object(ADAPTER, "load_source") as loader, mock.patch.object(ADAPTER, "WorkUnit") as unit:
            for name, test, tiling in invalid:
                with self.subTest(instance=name, test=test, tiling=tiling), self.assertRaises(ValueError):
                    ADAPTER.resolve("unused", name, test, tiling, defaults, "unused")
            loader.assert_not_called()
            unit.assert_not_called()

    def test_missing_and_symlink_source_rejected_without_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            instance = CONTROL.INSTANCES[0]
            (root / instance).mkdir()
            (root / "target.py").write_bytes(b"raise RuntimeError('must_not_import')\n")
            with mock.patch.object(ADAPTER.importlib.util, "spec_from_file_location") as loader:
                with self.assertRaisesRegex(ValueError, "instance_not_accepted_for_ci"):
                    ADAPTER.load_source(root, "unknown")
                with self.assertRaisesRegex(ValueError, "source_not_regular"):
                    ADAPTER.load_source(root, instance)
                (root / instance / "source.py").symlink_to(root / "target.py")
                with self.assertRaisesRegex(ValueError, "source_not_regular"):
                    ADAPTER.load_source(root, instance)
                loader.assert_not_called()


class FrozenSuiteTests(unittest.TestCase):
    names = ("ci_manifest.json", *(instance + "/source.py" for instance in CONTROL.INSTANCES))

    def snapshot(self, names=None, mode="100644", kind="blob"):
        names = self.names if names is None else names
        tree = b"".join(f"{mode} {kind} {'d' * 40}\t{CONTROL.SUITE}/{name}\0".encode() for name in names)
        base = "a" * 40
        with mock.patch.object(CONTROL, "git", return_value=tree) as git, \
                mock.patch.object(CONTROL, "git_file", side_effect=lambda _, sha, path: path.encode()) as files:
            entries = CONTROL.suite_snapshot("unused", base)
        self.assertEqual(git.call_args.args, ("unused", "ls-tree", "-rz", base, "--", CONTROL.SUITE))
        self.assertEqual([call.args[1] for call in files.call_args_list], [base] * len(names))
        return entries

    def stage(self, root):
        entries = []
        for name in sorted(self.names):
            data = b"{}\n" if name == "ci_manifest.json" else b"# frozen fixture; never imported\n"
            CONTROL.atomic_bytes(root / "suite" / name, data)
            entries.append({"path": name, "mode": "100644", "sha256": CONTROL.digest(data)})
        CONTROL.write_json(root / "suite_files.json", entries)
        req = request()
        req["suite_sha256"] = CONTROL.digest(CONTROL.canonical(entries))
        req["manifest_sha256"] = CONTROL.digest(b"{}\n")
        req["request_id"] = CONTROL.seal_request(req)
        return req, entries

    def test_snapshot_is_sorted_and_reads_only_the_frozen_base(self):
        entries = self.snapshot(tuple(reversed(self.names)))
        self.assertEqual([item["path"] for item in entries], sorted(self.names))
        for item in entries:
            self.assertEqual(item["sha256"], CONTROL.digest((CONTROL.SUITE + "/" + item["path"]).encode()))

    def test_base_missing_manifest_or_either_default_source_is_rejected(self):
        for missing in self.names:
            with self.subTest(missing=missing), \
                    self.assertRaisesRegex(CONTROL.Rejected, "base_default_suite_missing"):
                self.snapshot(tuple(name for name in self.names if name != missing))

    def test_base_links_submodules_and_package_entry_are_rejected(self):
        for mode, kind in (("120000", "blob"), ("160000", "commit")):
            with self.subTest(mode=mode, kind=kind), \
                    self.assertRaisesRegex(CONTROL.Rejected, "suite_link_or_submodule"):
                self.snapshot(mode=mode, kind=kind)
        with self.assertRaisesRegex(CONTROL.Rejected, "suite_must_not_be_package"):
            self.snapshot(self.names + ("__init__.py", ))

    def test_staged_valid_identity_then_metadata_body_or_manifest_tampering(self):
        for mutation in ("none", "metadata", "body", "manifest"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req, entries = self.stage(root)
                if mutation == "none":
                    CONTROL.check_staged_suite(root, req)
                    continue
                if mutation == "metadata":
                    manifest_entry = next(item for item in entries if item["path"] == "ci_manifest.json")
                    manifest_entry["sha256"] = "0" * 64
                    CONTROL.write_json(root / "suite_files.json", entries)
                    code = "staged_suite_identity"
                elif mutation == "body":
                    CONTROL.atomic_bytes(root / "suite" / self.names[1], b"# changed body\n")
                    code = "staged_suite_digest"
                else:
                    # 即使攻击者同步修改manifest正文和suite清单，独立冻结manifest摘要仍须拒绝。
                    CONTROL.atomic_bytes(root / "suite/ci_manifest.json", b'{"changed":true}\n')
                    manifest_entry = next(item for item in entries if item["path"] == "ci_manifest.json")
                    manifest_entry["sha256"] = CONTROL.digest(b'{"changed":true}\n')
                    CONTROL.write_json(root / "suite_files.json", entries)
                    req["suite_sha256"] = CONTROL.digest(CONTROL.canonical(entries))
                    code = "staged_manifest_digest"
                with self.assertRaisesRegex(CONTROL.Rejected, code):
                    CONTROL.check_staged_suite(root, req)

    def test_staged_absolute_and_parent_traversal_rejected_before_file_read(self):
        for path in ("/outside/source.py", "../outside/source.py", "nested/../../source.py"):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                req, entries = self.stage(root)
                entries[0]["path"] = path
                CONTROL.write_json(root / "suite_files.json", entries)
                req["suite_sha256"] = CONTROL.digest(CONTROL.canonical(entries))
                with self.assertRaisesRegex(CONTROL.Rejected, "staged_suite_path"):
                    CONTROL.check_staged_suite(root, req)

    def test_staged_symlink_source_rejected_even_when_target_digest_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            req, _ = self.stage(root)
            path = root / "suite" / self.names[1]
            target = root / "unchanged.py"
            path.rename(target)
            path.symlink_to(target)
            with self.assertRaises(OSError):
                CONTROL.check_staged_suite(root, req)


class BuildEnvironmentTests(unittest.TestCase):
    """pod 内构建：构建依赖来源、隔离环境与失败日志尾部。"""

    def test_requirements_cover_declared_build_requirements(self):
        # execute 用 --no-build-isolation 构建，构建依赖只能来自 python/requirements.txt。
        pyproject = (PATH.parents[2] / "pyproject.toml").read_text(encoding="utf-8")
        declared = re.search(r"^\[build-system\]\s*\nrequires\s*=\s*\[(.*?)\]", pyproject, re.S)
        self.assertIsNotNone(declared)
        required = set(re.findall(r'"([^"]+)"', declared.group(1)))
        installed = {
            line.strip()
            for line in (PATH.parents[2] / "python/requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
        self.assertTrue(required)
        self.assertEqual(sorted(required - installed), [])

    def test_dependency_environment_matches_integration_test_pip_configuration(self):
        # integration-tests-ppu.yml：pip install -r python/requirements.txt -i <镜像>，不依赖环境变量里的源。
        env = {
            "PATH": "/usr/bin", "HOME": "/side/home", "PIP_CACHE_DIR": "/side/pip-cache", "PIP_NO_INDEX": "1",
            "PIP_CONFIG_FILE": os.devnull
        }
        opened = CONTROL.dependency_environment(env)
        self.assertNotIn("PIP_NO_INDEX", opened)
        # 两侧共用根目录下的下载缓存，而不是各侧目录下的那份。
        self.assertEqual(
            opened,
            {"PATH": "/usr/bin", "HOME": "/side/home", "PIP_CACHE_DIR": "/pip-cache", "PIP_CONFIG_FILE": os.devnull})
        self.assertEqual(env["PIP_NO_INDEX"], "1")
        self.assertEqual(env["PIP_CACHE_DIR"], "/side/pip-cache")
        self.assertTrue(CONTROL.DEPENDENCY_INDEX.startswith("https://"))

    def test_dependency_environment_keeps_pod_proxy_settings_only(self):
        # pod 访问 pip 源须经出口代理：依赖安装沿用 pod 的代理设置，构建与测量环境仍不继承。
        isolated = {"PATH": "/usr/bin", "PIP_NO_INDEX": "1", "PIP_CACHE_DIR": "/side/pip-cache"}
        with mock.patch.dict(
                os.environ, {
                    "https_proxy": "http://proxy.example:3128", "no_proxy": "localhost,.example", "https_proxy".upper():
                    "http://upper.example:3128", "GH_TOKEN": "secret"
                }):
            opened = CONTROL.dependency_environment(isolated)
            self.assertEqual(
                opened, {
                    "PATH": "/usr/bin", "PIP_CACHE_DIR": "/pip-cache", "https_proxy": "http://proxy.example:3128",
                    "no_proxy": "localhost,.example", "HTTPS_PROXY": "http://upper.example:3128"
                })
            self.assertEqual(isolated, {"PATH": "/usr/bin", "PIP_NO_INDEX": "1", "PIP_CACHE_DIR": "/side/pip-cache"})
            self.assertNotIn("GH_TOKEN", opened)
        with mock.patch.dict(os.environ, {"https_proxy": ""}):
            self.assertNotIn("https_proxy", CONTROL.dependency_environment(isolated))

    def test_isolated_environment_ignores_baked_pip_index_and_credentials(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                os.environ, {
                    "PIP_INDEX_URL": "http://unreachable.internal/simple", "PIP_TRUSTED_HOST": "internal", "GH_TOKEN":
                    "secret", "https_proxy": "http://proxy.example:3128", "PPU_SDK": "/usr/local/PPU_SDK",
                    "PPU_SDK_PASSWORD": "secret"
                }):
            env = CONTROL.isolated_environment(Path(directory).resolve())
        for key in ("PIP_INDEX_URL", "PIP_TRUSTED_HOST", "GH_TOKEN", "https_proxy", "PPU_SDK_PASSWORD"):
            self.assertNotIn(key, env)
        # PPU 后端按 PPU_SDK 定位 ppu-llc，SDK 的 RTC 也按它选择头文件。
        self.assertEqual(env["PPU_SDK"], "/usr/local/PPU_SDK")
        self.assertEqual(env["PIP_NO_INDEX"], "1")
        self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)

    def test_failed_step_reports_reason_with_log_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "step.log").write_text("".join(f"line {index}\n" for index in range(60)), encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), \
                    self.assertRaisesRegex(CONTROL.Rejected, "^wheel_build_failed$"):
                CONTROL.require_succeeded(1, root / "step.log", "wheel_build_failed")
            self.assertIn("model-op-perf: wheel_build_failed; last lines of step.log:", errors.getvalue())
            self.assertIn("line 20\n", errors.getvalue())
            self.assertNotIn("line 19\n", errors.getvalue())
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaisesRegex(CONTROL.Rejected, "^step_failed$"):
                CONTROL.require_succeeded(1, root / "missing.log", "step_failed")
            self.assertEqual(errors.getvalue(), "")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                CONTROL.require_succeeded(0, root / "step.log", "unused")
            self.assertEqual(errors.getvalue(), "")

    def test_timed_out_step_reports_reason_with_log_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            log = root / "slow.log"
            errors = io.StringIO()
            command = [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(60)"]
            with contextlib.redirect_stderr(errors), \
                    self.assertRaisesRegex(CONTROL.Rejected, "^process_timeout$"):
                CONTROL.run_process(command, root, {}, log, 2)
            self.assertIn("model-op-perf: process_timeout; last lines of slow.log:\nstarted", errors.getvalue())

    def test_dependency_install_switches_mirror_after_timeout_or_failure(self):
        # 首选镜像超时或失败后换备用镜像重试，输出追加到同一份日志；最后一次仍超时则原样抛出 process_timeout。
        self.assertEqual(len(CONTROL.DEPENDENCY_INDEXES), len(CONTROL.DEPENDENCY_TIMEOUTS))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            log = root / "dependencies.log"
            calls = []

            def slow_then_ok(command, cwd, env, path, timeout, deadline=None, append=False):
                calls.append((command[command.index("-i") + 1], timeout, append))
                if len(calls) == 1:
                    raise CONTROL.Rejected("process_timeout")
                path.write_text("retry\n", encoding="utf-8")
                return 0

            with mock.patch.object(CONTROL, "run_process", slow_then_ok):
                self.assertEqual(CONTROL.install_dependencies("python", "requirements.txt", root, {}, log, None), 0)
            self.assertEqual(calls, [(CONTROL.DEPENDENCY_INDEX, 1800, False),
                                     (CONTROL.FALLBACK_DEPENDENCY_INDEX, 900, True)])
            self.assertEqual(log.read_text(encoding="utf-8"), "retry\n")
            calls.clear()

            def failing(command, cwd, env, path, timeout, deadline=None, append=False):
                calls.append(append)
                return 1

            errors = io.StringIO()
            with mock.patch.object(CONTROL, "run_process", failing), contextlib.redirect_stderr(errors):
                self.assertEqual(CONTROL.install_dependencies("python", "requirements.txt", root, {}, log, None), 1)
            self.assertEqual(calls, [False, True])
            self.assertEqual(errors.getvalue().count("model-op-perf: build_dependencies_install_failed;"), 2)
            calls.clear()

            def always_slow(command, cwd, env, path, timeout, deadline=None, append=False):
                calls.append(append)
                raise CONTROL.Rejected("process_timeout")

            with mock.patch.object(CONTROL, "run_process", always_slow), \
                    self.assertRaisesRegex(CONTROL.Rejected, "^process_timeout$"):
                CONTROL.install_dependencies("python", "requirements.txt", root, {}, log, None)
            self.assertEqual(calls, [False, True])
            # 真实子进程：追加模式把第二次输出接到同一份日志，默认模式拒绝覆盖已有日志。
            for index, append in enumerate((False, True)):
                CONTROL.run_process([sys.executable, "-c", f"print('attempt {index}')"], root, {}, root / "append.log",
                                    30, append=append)
            self.assertEqual((root / "append.log").read_text(encoding="utf-8").splitlines(), ["attempt 0", "attempt 1"])
            with self.assertRaises(FileExistsError):
                CONTROL.run_process([sys.executable, "-c", "print('third')"], root, {}, root / "append.log", 30)
            # pod 以 root 写入、非 root 的 runner 读取：交付文件与日志必须全局可读，即使 pod 的 umask 是 077。
            previous = os.umask(0o077)
            try:
                CONTROL.atomic_bytes(root / "delivered.json", b"{}\n")
                CONTROL.run_process([sys.executable, "-c", "print('log')"], root, {}, root / "delivered.log", 30)
            finally:
                os.umask(previous)
            for name in ("delivered.json", "delivered.log"):
                self.assertEqual(stat.S_IMODE(os.stat(root / name).st_mode), 0o644, name)

    def test_report_waits_boundedly_for_results_to_become_visible(self):
        # 对账前有界等待 completion.json 可读：成功后最多等 RESULT_VISIBILITY_TIMEOUT，cluster 未成功只等两个周期；
        # 本地调用 report（无 GITHUB_RUN_ID）不等待。
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sleeps = []

            def appearing(index):
                sleeps.append(index)
                if len(sleeps) == 3:
                    CONTROL.write_json(root / "completion.json", {"status": "succeeded"})

            errors = io.StringIO()
            with mock.patch.object(CONTROL.time, "sleep", appearing), contextlib.redirect_stderr(errors):
                waited = CONTROL.wait_for_results(root, "succeeded", limit=300, pause=15)
            self.assertEqual((waited, sleeps), (45, [15, 15, 15]))
            self.assertEqual(errors.getvalue().count("results not visible yet ("), 3)
            self.assertIn("results not visible yet (FileNotFoundError); waited 30s of 300s", errors.getvalue())
            (root / "completion.json").unlink()
            sleeps.clear()

            def never(seconds):
                sleeps.append(seconds)

            errors = io.StringIO()
            with mock.patch.object(CONTROL.time, "sleep", never), contextlib.redirect_stderr(errors):
                self.assertEqual(CONTROL.wait_for_results(root, "failed", limit=300, pause=15), 30)
            self.assertEqual(sleeps, [15, 15])
            self.assertTrue(errors.getvalue().endswith("results still unreadable after 30s: FileNotFoundError\n"))
            self.assertEqual(CONTROL.wait_for_results(root / "missing", "succeeded", limit=0, pause=15), 0)
            req = request()
            with mock.patch.object(CONTROL, "wait_for_results") as waiting:
                report_fixture(root, req, succeeded=True)
            waiting.assert_not_called()
            with mock.patch.dict(
                    os.environ, {
                        "GITHUB_RUN_ID": req["run_id"], "GITHUB_RUN_ATTEMPT": req["run_attempt"],
                        "GITHUB_REPOSITORY": req["repository"], "GITHUB_STEP_SUMMARY": str(root / "summary.md")
                    }), mock.patch.object(CONTROL, "wait_for_results", return_value=0) as waiting, \
                    mock.patch.object(CONTROL, "verify_local_control"), contextlib.redirect_stderr(io.StringIO()):
                CONTROL.report(
                    mock.Mock(request=root / "approval.json", repository="unused", results=root / "incoming",
                              output=root / "ci-bundle", cluster_status="succeeded"))
            waiting.assert_called_once_with(root / "incoming", "succeeded")

    def test_every_build_step_log_is_an_expected_result_log(self):
        # execute 为两侧各交付四份构建步骤日志；报告与NAS元数据按同一份清单核对，缺一项即判为意外文件。
        logs = CONTROL.expected_logs()
        for side in ("OLD", "NEW"):
            for step in ("venv", "dependencies", "build", "install"):
                self.assertIn(side + "." + step + ".log", logs)
        self.assertEqual(len(logs), 2 * 3 * len(CONTROL.INSTANCES) + 8)

    def test_measurement_receives_the_trusted_controller_path(self):
        # controller 显式给出可信 controller 的路径，measurement.py 不依赖自身所在的目录层级。
        self.assertRegex(PATH.read_text(encoding="utf-8"),
                         r'str\(measurement\), "--control",\s*str\(Path\(args\.repository\) / CONTROLLER\)')
        completed = subprocess.run([sys.executable, "-I", str(TIMER_PATH), "--suite", "unused"], capture_output=True,
                                   text=True)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--control", completed.stderr)

    def test_wheel_files_are_hashed_in_chunks_within_bounds(self):
        # libtriton.so 等共享库远大于普通文件：逐块计算摘要，不整体读入，超限按原因码拒绝。
        body = bytes(range(256)) * 5000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "lib.so"
            path.write_bytes(body)
            self.assertEqual(TIMER.installed_digest(path, len(body), CONTROL.require), hashlib.sha256(body).digest())
            with self.assertRaisesRegex(CONTROL.Rejected, "^wheel_expansion_limit$"):
                TIMER.installed_digest(path, len(body) - 1, CONTROL.require)
        packed = io.BytesIO(body)
        packed.read(1000)
        self.assertEqual(TIMER.stream_digest(packed, len(body), CONTROL.require), hashlib.sha256(body[1000:]).digest())
        with self.assertRaisesRegex(CONTROL.Rejected, "^wheel_expansion_limit$"):
            TIMER.stream_digest(io.BytesIO(body), 1024, CONTROL.require)


if __name__ == "__main__":
    unittest.main()
