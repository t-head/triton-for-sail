# SPDX-License-Identifier: MIT
"""可信 model_op 控制端；执行对象仅限维护者明确批准的同仓代码。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import signal
import stat
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from datetime import datetime
from pathlib import Path, PurePosixPath

SUITE = "python/benchmark/model_op"
CONTROLLER = ".github/ppu-ci/model_op_perf.py"
WORKFLOW = ".github/workflows/ppu-model-op-perf-bot.yml"
# push 调试路径专用分支：跳过 main 部署门禁，OLD/NEW 取前后两次 push，结果仅入 Step Summary 与 artifact。
DEBUG_BRANCH = "feature/model-op-perf-ci"
# 首推因 before 全零而 fail-closed；自第二次 push 起 before 指向上一次已含冻结套件的 head，进入真实比较。
MAX_REQUEST_ZIP = 2 * 1024 * 1024 + 65536
INSTANCES = (
    "matmul_kernel_triton_basic",
    "rms_norm_kernel_triton_vllm",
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
    "mean_kernel_triton_vllm",
    "parallel_nsa_fwd_kernel_triton_fla",
    "softmax_single_block_forward_kernel_triton_liger",
    "topk_backward_triton_triton_kernels",
    "triton_rope_triton_liger",
)
ORDER = (("OLD", "NEW"), ("NEW", "OLD"), ("OLD", "NEW"))
SHA = re.compile(r"[0-9a-f]{40}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
IMAGE = re.compile(r"[a-zA-Z0-9./:_-]+(?::[a-zA-Z0-9._-]+|@sha256:[0-9a-f]{64})\Z")
COMMAND = re.compile(r"\s*@ppu-regression\s+([0-9a-fA-F]{40})\s*\Z")
MAX_JSON = 2 * 1024 * 1024
MAX_LOG = 8 * 1024 * 1024
# 镜像烘入的 PIP_INDEX_URL 不可达，pod 出口网络拒绝 pypi.org 及其包文件服务器；构建依赖均为公开包，
# 与 integration-tests-ppu.yml 相同，按命令用 -i 指定公开镜像。
# pod 访问 pip 源经由出口代理，代理设置只在依赖安装步骤沿用。
PROXY_VARIABLES = ("http_proxy", "https_proxy", "no_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
                   "ALL_PROXY")
DEPENDENCY_INDEX = "https://mirrors.aliyun.com/pypi/simple/"
# 镜像下载偶发龟速（27.8 MB 的 cmake wheel 曾在 900 秒内下不完）：首选镜像放宽到 30 分钟，仍失败再换备用公开
# 镜像重试一次；pip 的 --timeout 只约束连接与单次读，对持续滴流的下载无效，只能靠总预算与换源。
FALLBACK_DEPENDENCY_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple/"
DEPENDENCY_INDEXES = (DEPENDENCY_INDEX, FALLBACK_DEPENDENCY_INDEX)
DEPENDENCY_TIMEOUTS = (1800, 900)
MAX_TOTAL = 160 * 1024 * 1024
PERMISSIONS = {"write", "maintain", "admin"}


class Rejected(RuntimeError):
    """可公开的静态错误码；不回显候选输出、内部地址或令牌。"""


def require(condition, code):
    if not condition:
        raise Rejected(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def full_sha(value):
    require(isinstance(value, str) and SHA.fullmatch(value), "invalid_full_sha")
    return value


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def parse_json(data):
    require(len(data) <= MAX_JSON, "json_size_limit")
    try:
        return json.loads(data, object_pairs_hook=unique_object, parse_constant=lambda _:
                          (_ for _ in ()).throw(Rejected("nonfinite_json")))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise Rejected("invalid_json") from exc


def open_directory(path):
    """逐路径分量 nofollow，避免仅检查最后一层而跟随父目录链接。"""
    absolute = Path(os.path.abspath(path))
    fd = os.open(absolute.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in absolute.parts[1:]:
            new_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def bounded_read(root, name, limit=MAX_JSON):
    require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", name), "invalid_result_name")
    directory = open_directory(root)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            before = os.fstat(fd)
            require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, "result_not_regular")
            require(before.st_size <= limit, "result_too_large")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(limit + 1)
            after = os.fstat(fd)
            require(len(data) <= limit and len(data) == before.st_size, "result_size_changed")
            require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (after.st_size, after.st_mtime_ns,
                                                                                 after.st_ctime_ns), "result_changed")
            return data
        finally:
            os.close(fd)
    finally:
        os.close(directory)


def load_json(path):
    path = Path(path)
    return parse_json(bounded_read(path.parent, path.name))


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    directory = open_directory(path.parent)
    temporary = f".{path.name}.{os.getpid()}.{time.monotonic_ns()}"
    try:
        # 交付到 NAS 的文件由 pod 内的 root 写入，而 runner 容器是非 root：必须全局可读，否则对账步骤全部 EACCES。
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, value):
    atomic_bytes(path, canonical(value) + b"\n")


def seal_request(request):
    return digest(canonical({k: v for k, v in request.items() if k != "request_id"}))


def check_request(request):
    require(type(request.get("schema_version")) is int and request["schema_version"] == 1, "request_schema")
    require(
        set(request) == {
            "schema_version", "request_id", "repository", "base_sha", "head_sha", "control_sha", "actor", "actor_id",
            "event_name", "pr_number", "comment_id", "approval_body", "run_id", "run_attempt", "board", "image",
            "deployment_confirmed", "suite_sha256", "manifest_sha256", "controller_sha256", "timer_sha256",
            "adapter_sha256", "source_archive_sha256"
        }, "request_fields")
    require(type(request["actor_id"]) is int and request["actor_id"] > 0, "request_actor")
    require(request["event_name"] in {"issue_comment", "workflow_dispatch", "push"}, "request_event")
    require(request["pr_number"] is None or (type(request["pr_number"]) is int and request["pr_number"] > 0),
            "request_pr")
    if request["event_name"] == "issue_comment":
        require(
            type(request["comment_id"]) is int and request["comment_id"] > 0 and request["pr_number"] is not None
            and isinstance(request["approval_body"], str) and COMMAND.fullmatch(request["approval_body"]) is not None
            and COMMAND.fullmatch(request["approval_body"]).group(1).lower() == request["head_sha"], "request_approval")
    else:
        require(request["comment_id"] is None and request["approval_body"] is None, "request_dispatch")
    require(
        set(request["source_archive_sha256"]) == {"OLD", "NEW"} and all(
            isinstance(value, str) and DIGEST.fullmatch(value) for value in request["source_archive_sha256"].values()),
        "request_archive_digest")
    require(request.get("request_id") == seal_request(request), "request_identity")
    for field in ("base_sha", "head_sha", "control_sha"):
        full_sha(request[field])
    for field in ("suite_sha256", "manifest_sha256", "controller_sha256", "timer_sha256", "adapter_sha256"):
        require(DIGEST.fullmatch(request[field]), "request_digest")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", request["repository"]), "request_repository")
    require(request["board"] == "ZW-M890P", "request_board")
    require(all(re.fullmatch(r"[1-9][0-9]*", request[k]) for k in ("run_id", "run_attempt")), "request_run")
    require(IMAGE.fullmatch(request["image"]), "image_reference_invalid")
    require(request["deployment_confirmed"] is True, "deployment_disabled")
    return request


class NoRedirect(urllib.request.HTTPRedirectHandler):

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Rejected("api_redirect_rejected")


class ArchiveRedirect(urllib.request.HTTPRedirectHandler):

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def positive_id(value):
    require((type(value) is int and value > 0) or (isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value)),
            "invalid_positive_id")
    return int(value)


def manual_pr(value):
    require(isinstance(value, str), "invalid_manual_pr")
    return None if value == "" else positive_id(value)


def check_binding(args):
    require(
        isinstance(args.freeze_attempt, str) and args.freeze_attempt == os.environ["GITHUB_RUN_ATTEMPT"],
        "request_attempt_missing_Re-run all jobs")
    positive_id(args.freeze_attempt)
    positive_id(args.artifact_id)


def verify_request(args):
    request = check_request(load_json(args.request))
    current_request(request)
    require(request["request_id"] == os.environ.get("EXPECTED_REQUEST_ID"), "resolver_request_id_changed")
    verify_local_control(request, args.repository)


def read_request_zip(data):
    require(len(data) <= MAX_REQUEST_ZIP, "request_zip_size_limit")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            require(len(members) == 1, "request_zip_members")
            member = members[0]
            mode = member.external_attr >> 16
            require(
                member.filename == member.orig_filename == "request.json" and not member.is_dir()
                and (stat.S_IFMT(mode) in {0, stat.S_IFREG}) and not member.flag_bits & 1
                and member.compress_type in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}, "request_zip_path_or_type")
            require(0 < member.file_size <= MAX_JSON and member.compress_size <= MAX_REQUEST_ZIP,
                    "request_zip_expansion_limit")
            with archive.open(member) as stream:
                raw = stream.read(MAX_JSON + 1)
            require(len(raw) == member.file_size and len(raw) <= MAX_JSON, "request_zip_expansion_limit")
            return check_request(parse_json(raw))
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error) as exc:
        raise Rejected("request_zip_invalid") from exc


def api_rejection(exc):
    """HTTP 错误的原因码：状态码加 GitHub 返回的 message（仅小写字母、数字、下划线，限长）；不含 URL 与其余响应体。"""
    code = f"github_api_http_{exc.code}"
    try:
        message = parse_json(exc.read(4096))["message"]
    except (Rejected, AttributeError, OSError, ValueError, TypeError, KeyError):
        return code
    slug = re.sub(r"[^a-z0-9]+", "_", str(message).lower()).strip("_")[:60].rstrip("_")
    return code + "_" + slug if slug else code


class GitHub:

    def __init__(self, repository, token):
        require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository), "invalid_repository")
        require(bool(token), "missing_read_token")
        self.repository = repository
        self.token = token

    def call(self, endpoint, method="GET", body=None):
        require((endpoint == "" or endpoint.startswith("/")) and ".." not in endpoint, "invalid_api_endpoint")
        url = "https://api.github.com/repos/" + self.repository + endpoint
        request = urllib.request.Request(
            url, data=None if body is None else canonical(body), method=method, headers={
                "Authorization": "Bearer " + self.token, "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"
            })
        try:
            with urllib.request.build_opener(NoRedirect()).open(request, timeout=30) as response:
                require(response.geturl() == url, "api_redirect")
                require(response.status == {"GET": 200, "POST": 201, "PATCH": 200}.get(method), "api_status")
                data = response.read(MAX_JSON + 1)
                require(len(data) <= MAX_JSON, "api_response_too_large")
                return parse_json(data)
        except urllib.error.HTTPError as exc:
            raise Rejected(api_rejection(exc)) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise Rejected("github_api_failed") from exc

    def pages(self, endpoint, key=None):
        items = []
        total = None
        for page in range(1, 11):
            value = self.call(f"{endpoint}?per_page=100&page={page}")
            if key is not None:
                require(
                    isinstance(value, dict) and type(value.get("total_count")) is int
                    and 0 <= value["total_count"] < 1000, "pagination_limit_or_protocol")
                require(total is None or total == value["total_count"], "pagination_changed")
                total = value["total_count"]
                value = value.get(key)
            require(
                isinstance(value, list) and len(value) <= 100
                and all(isinstance(item, dict) and type(item.get("id")) is int and item["id"] > 0 for item in value),
                "pagination_protocol")
            items.extend(value)
            require(len(items) < 1000 and len({item["id"] for item in items}) == len(items), "pagination_incomplete")
            if len(value) < 100:
                require(total is None or total == len(items), "pagination_incomplete")
                return items
        raise Rejected("pagination_limit_new_request_required")

    def download_request(self, artifact_id):
        artifact_id = positive_id(artifact_id)
        url = f"https://api.github.com/repos/{self.repository}/actions/artifacts/{artifact_id}/zip"
        first = urllib.request.Request(
            url, headers={
                "Authorization": "Bearer " + self.token, "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28"
            })
        # 只捕获官方302，不让urllib把GitHub token带到第二跳。
        try:
            with urllib.request.build_opener(ArchiveRedirect()).open(first, timeout=30):
                raise Rejected("artifact_redirect_required")
        except urllib.error.HTTPError as exc:
            try:
                require(exc.code == 302, "request_evidence_expired_or_unavailable_new_request_required")
                signed = exc.headers.get("Location", "")
            finally:
                exc.close()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise Rejected("request_download_failed_new_request_required") from exc
        parsed = urllib.parse.urlsplit(signed)
        host = parsed.hostname or ""
        require(
            parsed.scheme == "https" and parsed.username is None and parsed.password is None
            and parsed.port in {None, 443} and not parsed.fragment and any(
                host.endswith(suffix)
                for suffix in (".blob.core.windows.net", ".s3.amazonaws.com", ".actions.githubusercontent.com")),
            "artifact_signed_url_rejected")
        second = urllib.request.Request(signed, headers={"Accept": "application/octet-stream"})
        try:
            with urllib.request.build_opener(NoRedirect()).open(second, timeout=30) as response:
                require(response.status == 200 and response.geturl() == signed, "artifact_download_protocol")
                data = response.read(MAX_REQUEST_ZIP + 1)
                require(len(data) <= MAX_REQUEST_ZIP, "request_zip_size_limit")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise Rejected("request_download_failed_new_request_required") from exc
        return read_request_zip(data)

    def permission(self, actor):
        require(re.fullmatch(r"[A-Za-z0-9-]+", actor), "invalid_actor")
        info = self.call("/collaborators/" + actor + "/permission")
        require(info.get("permission") in PERMISSIONS, "unauthorized_actor")
        require(type(info["user"]["id"]) is int and info["user"]["id"] > 0, "collaborator_identity_protocol")
        return info["user"]["id"]

    def main(self):
        require(self.call("").get("default_branch") == "main", "default_branch_must_be_main")
        branch = self.call("/branches/main")
        return full_sha(branch["commit"]["sha"])

    def ancestor(self, sha, main):
        comparison = self.call("/compare/" + full_sha(sha) + "..." + full_sha(main))
        return comparison.get("status") in {"ahead", "identical"}

    def trusted_pr(self, number, head):
        require(type(number) is int and number > 0, "invalid_pr_number")
        pr = self.call(f"/pulls/{number}")
        require(pr.get("state") == "open" and not pr.get("merged"), "pr_not_open")
        require(pr["base"]["ref"] == "main", "pr_base_not_main")
        require(pr["base"]["repo"]["full_name"] == self.repository, "foreign_base")
        require(pr["head"]["repo"] is not None and pr["head"]["repo"]["full_name"] == self.repository, "fork_rejected")
        require(pr["head"]["sha"] == head, "approved_head_changed")
        return pr


def git(repository, *arguments):
    result = subprocess.run(["git", "-C", str(repository), *arguments], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=120, check=False)
    require(result.returncode == 0, "git_read_failed")
    return result.stdout


def git_file(repository, sha, path):
    return git(repository, "show", full_sha(sha) + ":" + path)


def suite_snapshot(repository, sha):
    tree = git(repository, "ls-tree", "-rz", full_sha(sha), "--", SUITE)
    require(bool(tree), "base_suite_missing_initialize_main_first")
    entries = []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, _oid = metadata.decode().split()
        require(mode in {"100644", "100755"} and kind == "blob", "suite_link_or_submodule")
        path = name.decode("utf-8")
        require(path.startswith(SUITE + "/"), "suite_path")
        data = git_file(repository, sha, path)
        require(len(data) <= MAX_LOG, "suite_file_too_large")
        entries.append({"path": path[len(SUITE) + 1:], "mode": mode, "sha256": digest(data)})
    names = {item["path"] for item in entries}
    require("ci_manifest.json" in names and all(instance + "/source.py" in names for instance in INSTANCES),
            "base_default_suite_missing")
    require("__init__.py" not in names, "suite_must_not_be_package")
    return sorted(entries, key=lambda item: item["path"])


def resolve(args):
    event_name = os.environ["GITHUB_EVENT_NAME"]
    debug_push = event_name == "push"
    # push 调试路径仅供 feature 分支冒烟，跳过 main 部署门禁；镜像引用（tag 或 digest pin）仍然必需。
    if not debug_push:
        require(os.environ.get("MODEL_OP_PERF_ENABLED") == "true", "deployment_disabled")
        require(os.environ.get("MODEL_OP_DEPLOYMENT_CONFIRMED") == "true", "deployment_identity_unconfirmed")
    image = os.environ.get("MODEL_OP_IMAGE", "")
    require(IMAGE.fullmatch(image), "image_reference_invalid")
    repository = os.environ["GITHUB_REPOSITORY"]
    api = GitHub(repository, os.environ.get("GH_TOKEN"))
    event = load_json(os.environ["GITHUB_EVENT_PATH"])
    require(event["repository"]["full_name"] == repository, "event_repository")
    control = full_sha(os.environ["GITHUB_WORKFLOW_SHA"])
    if debug_push:
        require(os.environ["GITHUB_REF"] == "refs/heads/" + DEBUG_BRANCH, "push_debug_branch_only")
    else:
        require(os.environ["GITHUB_REF"] == "refs/heads/main", "workflow_must_run_from_main")
        main = api.main()
        require(control == main, "trusted_control_changed_retry_from_main")
    actor = os.environ["GITHUB_ACTOR"]
    comment_id = None
    approval_body = None
    pr_number = None
    if event_name == "issue_comment":
        actor_id = api.permission(actor)
        require(event.get("action") == "created" and "pull_request" in event["issue"], "not_pr_created_comment")
        comment = event["comment"]
        require(comment["user"]["login"] == actor and comment["user"]["id"] == actor_id, "comment_actor")
        match = COMMAND.fullmatch(comment["body"])
        require(match is not None, "explicit_full_sha_command_required")
        head = match.group(1).lower()
        pr_number = event["issue"]["number"]
        pr = api.trusted_pr(pr_number, head)
        base = full_sha(pr["base"]["sha"])
        comment_id = comment["id"]
        approval_body = comment["body"]
        current = api.call(f"/issues/comments/{comment_id}")
        require(
            current["body"] == approval_body and current["user"]["id"] == actor_id
            and current["created_at"] == current["updated_at"]
            and current.get("issue_url") == f"https://api.github.com/repos/{repository}/issues/{pr_number}",
            "approval_comment_changed")
    elif event_name == "push":
        # push 调试路径不查协作者 REST 权限（能推送到该分支已证明写权限），身份直接取事件
        # sender，resolve 因此零 API 依赖；OLD=上一次push的head（须已含冻结套件），NEW=本次push；
        # 分支首推 fail-closed。真实 push 事件的 ref 带 refs/heads/ 前缀，两种形式均接受。
        sender = event.get("sender") or {}
        require(
            sender.get("login") == actor and type(sender.get("id")) is int and sender["id"] > 0, "push_sender_protocol")
        actor_id = sender["id"]
        require(
            event.get("ref") in (DEBUG_BRANCH, "refs/heads/" + DEBUG_BRANCH) and event.get("deleted") is False
            and event.get("forced") in (True, False), "push_event_protocol")
        base = full_sha(event.get("before"))
        head = full_sha(event.get("after"))
        require(base != "0" * 40, "push_base_unknown_second_push_required")
        require(base != head, "push_head_unchanged")
        require(str(event.get("head_commit", {}).get("id", "")).lower() == head, "push_head_commit_changed")
    else:
        require(event_name == "workflow_dispatch", "unsupported_event")
        actor_id = api.permission(actor)
        inputs = event["inputs"]
        base = full_sha(inputs.get("base_sha"))
        head = full_sha(inputs.get("head_sha"))
        pr_number = manual_pr(inputs.get("pr_number", ""))
        if pr_number is not None:
            api.trusted_pr(pr_number, head)
        else:
            require(api.ancestor(head, main), "manual_head_requires_trusted_pr")
    for sha in {base, head, control}:
        git(args.repository, "fetch", "--no-tags", "origin", sha)
    if debug_push:
        # 本地确认 OLD 是 NEW 的祖先（同分支前后两次 push）；非祖先关系 fail-closed。
        git(args.repository, "merge-base", "--is-ancestor", base, head)
    else:
        require(api.ancestor(base, main), "base_not_main_history")
    entries = suite_snapshot(args.repository, base)
    archive_digests = {}
    for side, sha in (("OLD", base), ("NEW", head)):
        archive = git(args.repository, "archive", "--format=tar", sha)
        require(len(archive) <= 1024 * 1024 * 1024, "source_archive_too_large")
        archive_digests[side] = digest(archive)
    request = {
        "schema_version": 1, "repository": repository, "base_sha": base, "head_sha": head, "control_sha": control,
        "actor": actor, "actor_id": actor_id, "event_name": event_name, "pr_number": pr_number, "comment_id":
        comment_id, "approval_body": approval_body, "run_id": os.environ["GITHUB_RUN_ID"], "run_attempt":
        os.environ["GITHUB_RUN_ATTEMPT"], "board": "ZW-M890P", "image": image, "deployment_confirmed": True,
        "source_archive_sha256": archive_digests, "suite_sha256": digest(canonical(entries)), "manifest_sha256":
        digest(git_file(args.repository, base, SUITE + "/ci_manifest.json")), "controller_sha256": digest(
            git_file(args.repository, control,
                     CONTROLLER)), "timer_sha256": digest(git_file(args.repository, control,
                                                                   SUITE + "/measurement.py")), "adapter_sha256":
        digest(git_file(args.repository, control, SUITE + "/bench_case.py"))
    }
    request["request_id"] = seal_request(request)
    check_request(request)
    write_json(args.output, request)
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"control_sha={control}\nrequest_id={request['request_id']}\n"
                         f"freeze_attempt={request['run_attempt']}\n")


def verify_local_control(request, repository):
    require(
        digest(bounded_read(Path(repository) / ".github/ppu-ci", "model_op_perf.py",
                            MAX_LOG)) == request["controller_sha256"], "controller_digest_changed")
    for name, field in (("measurement.py", "timer_sha256"), ("bench_case.py", "adapter_sha256")):
        require(
            digest(bounded_read(Path(repository) / SUITE, name, MAX_LOG)) == request[field],
            "trusted_helper_digest_changed")


def prepare(args):
    request = check_request(load_json(args.request))
    current_request(request)
    verify_local_control(request, args.repository)
    for sha in {request["base_sha"], request["head_sha"]}:
        git(args.repository, "fetch", "--no-tags", "origin", sha)
    output = Path(args.output)
    require(not output.exists(), "staging_already_exists")
    output.mkdir(parents=True)
    entries = suite_snapshot(args.repository, request["base_sha"])
    require(digest(canonical(entries)) == request["suite_sha256"], "suite_digest_changed")
    for entry in entries:
        destination = output / "suite" / entry["path"]
        require(not PurePosixPath(entry["path"]).is_absolute() and ".." not in PurePosixPath(entry["path"]).parts,
                "suite_path_traversal")
        atomic_bytes(destination, git_file(args.repository, request["base_sha"], SUITE + "/" + entry["path"]))
    archives = {}
    for side, field in (("OLD", "base_sha"), ("NEW", "head_sha")):
        archive = git(args.repository, "archive", "--format=tar", request[field])
        require(
            len(archive) <= 1024 * 1024 * 1024 and digest(archive) == request["source_archive_sha256"][side],
            "source_archive_changed")
        atomic_bytes(output / (side + ".tar"), archive)
        archives[side] = {"source_sha": request[field], "archive_sha256": digest(archive)}
    write_json(output / "archives.json", archives)
    write_json(output / "suite_files.json", entries)
    write_json(output / "request.json", request)


def terminate_group(process):
    for sig, budget in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            continue
        if sig == signal.SIGTERM:
            # 主进程退出不证明后代已退出；随后仍清理整组。
            time.sleep(0.1)
    require(process.poll() is not None, "process_cleanup_timeout")


def run_process(command, cwd, env, log, timeout, deadline=None, append=False):
    budget = min(timeout, max(0, deadline - time.monotonic())) if deadline else timeout
    require(budget > 0, "cluster_budget_exhausted")
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # 日志同样交读到 NAS 供非 root 的 runner 读取：显式 0644，不依赖 pod 的 umask。
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_EXCL), 0o644)
    os.fchmod(fd, 0o644)
    stream = os.fdopen(fd, "ab" if append else "wb")
    with stream:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if time.monotonic() - started >= budget:
                    terminate_group(process)
                    report_tail(log, "process_timeout")
                    raise Rejected("process_timeout")
                require(os.fstat(stream.fileno()).st_size <= MAX_LOG, "process_log_limit")
                time.sleep(0.1)
            require(os.fstat(stream.fileno()).st_size <= MAX_LOG, "process_log_limit")
            return process.returncode
        finally:
            terminate_group(process)


def report_tail(log, reason, limit=40):
    """把日志末尾若干行连同原因码写到 stderr；日志缺失或读失败时只保留原因码。"""
    try:
        tail = bounded_read(Path(log).parent, Path(log).name, MAX_LOG).decode("utf-8", "replace").splitlines()
    except (Rejected, OSError):
        tail = []
    if tail:
        print(f"model-op-perf: {reason}; last lines of {Path(log).name}:", file=sys.stderr)
        print("\n".join(tail[-limit:]), file=sys.stderr)


def require_succeeded(returncode, log, reason, limit=40):
    """步骤失败时先把日志末尾若干行写到 stderr，再按原因码失败；完整日志仍按原样交付。"""
    if returncode != 0:
        report_tail(log, reason, limit)
    require(returncode == 0, reason)


def install_dependencies(python, requirements, side_root, env, log, deadline):
    """按 DEPENDENCY_INDEXES 依次尝试；上一次失败或超时就换下一个镜像，输出追加到同一份日志。
    返回最后一次尝试的退出码，由调用方判定；最后一次尝试仍超时则原样抛出 process_timeout。"""
    command = [
        str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check", "--retries", "5", "--timeout", "60",
        "-r",
        str(requirements)
    ]
    rc = None
    last = len(DEPENDENCY_INDEXES) - 1
    for attempt, (index, limit) in enumerate(zip(DEPENDENCY_INDEXES, DEPENDENCY_TIMEOUTS)):
        try:
            rc = run_process(command + ["-i", index], side_root, env, log, limit, deadline, append=attempt > 0)
        except Rejected as error:
            if str(error) != "process_timeout" or attempt == last:
                raise
            continue
        if rc == 0:
            return 0
        report_tail(log, "build_dependencies_install_failed")
    return rc


def extract_source(archive, target):
    """不调用候选脚本；归档中的特殊文件、链接、路径穿越均拒绝。"""
    target = Path(target)
    require(not target.exists(), "source_already_exists")
    target.mkdir(parents=True)
    names = set()
    total = 0
    with tarfile.open(archive, "r:") as stream:
        for index, member in enumerate(stream):
            require(index < 100000, "source_file_count_limit")
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in member.name,
                    "source_path_traversal")
            require(member.name not in names, "source_duplicate_path")
            names.add(member.name)
            require(member.isdir() or member.isfile(), "source_special_file")
            destination = target / path
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                total += member.size
                require(total <= 1024 * 1024 * 1024, "source_expansion_limit")
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = stream.extractfile(member)
                require(source is not None, "source_unreadable")
                with source, open(destination, "xb") as output:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(remaining, 1024 * 1024))
                        require(bool(chunk), "source_truncated")
                        output.write(chunk)
                        remaining -= len(chunk)
                destination.chmod(0o755 if member.mode & 0o111 else 0o644)


def isolated_environment(side_root):
    # 只继承 SDK/设备运行时；不继承 GitHub、Code、发布或代理凭据。PPU_SDK 由 envsetup.sh 导出，PPU 后端据此
    # 定位 ppu-llc，SDK 的 RTC 也据此选择头文件。
    allowed = {
        "PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "PPU_SDK_HOME",
        "PPU_HOME", "PPU_SDK", "HGGC_HOME", "HGGC_RUNTIME_PATH", "CUDA_VISIBLE_DEVICES", "PPU_VISIBLE_DEVICES",
        "HGGC_VISIBLE_DEVICES"
    }
    env = {key: value for key, value in os.environ.items() if key in allowed}
    root = Path(side_root)
    directories = {
        "HOME": root / "home", "TMPDIR": root / "tmp", "XDG_CACHE_HOME": root / "xdg-cache", "TRITON_HOME":
        root / "home", "TRITON_CACHE_DIR": root / "jit-cache", "TORCHINDUCTOR_CACHE_DIR": root / "torch-cache",
        "TORCH_EXTENSIONS_DIR": root / "torch-extensions", "PIP_CACHE_DIR": root / "pip-cache"
    }
    for key, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update({
        "MAX_JOBS": "16", "BUILD_PLATFORM": "ubuntu", "BUILD_DEVICE_PPU": "1", "TRITON_LLVM_SYSTEM_SUFFIX":
        "ubuntu-x64", "TRITON_CACHE_DEPENDENCY_DOWNLOADS": "1", "TRITON_DEPENDENCY_BASE_URL":
        "https://download.t-head.cn/artifactory/generic-tools/triton/deps", "PYTHONNOUSERSITE": "1", "PIP_CONFIG_FILE":
        os.devnull, "PIP_NO_INDEX": "1", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"
    })
    return env


def dependency_environment(env):
    """仅构建依赖安装访问 pip 源：解除索引禁令，源地址由命令行的 -i 指定（与 integration-tests-ppu.yml 相同）；
    pod 访问 pip 源须经出口代理，故沿用 pod 的代理设置。其余变量不变，镜像自带的 pip 配置仍被屏蔽。
    两侧共用一份 pip 下载缓存（按 URL 寻址）：NEW 侧直接命中 OLD 侧已下载的 wheel，减少对镜像的依赖。"""
    opened = {key: value for key, value in env.items() if key != "PIP_NO_INDEX"}
    opened["PIP_CACHE_DIR"] = str(Path(env["PIP_CACHE_DIR"]).parents[1] / "pip-cache")
    for key in PROXY_VARIABLES:
        if os.environ.get(key):
            opened[key] = os.environ[key]
    return opened


def seed_llvm(source, env, shared_archives):
    info = load_json(Path(source) / "cmake/llvm-info.json")
    full_sha(info["llvm_hash"])
    require(type(info["build_number"]) is int and info["build_number"] > 0, "invalid_llvm_pin")
    expected = info["sha256sum"]["ubuntu-x64"]
    require(DIGEST.fullmatch(expected), "invalid_llvm_digest")
    name = f"llvm-{info['llvm_hash'][:8]}-ubuntu-x64-{info['build_number']}.tar.gz"
    # 仅复用固定 pin 的原始归档，先验摘要；不复制未经验证的已解压 SDK。
    if shared_archives:
        try:
            data = bounded_read(shared_archives, name, 1024 * 1024 * 1024)
        except FileNotFoundError:
            return
        require(digest(data) == expected, "shared_llvm_digest_mismatch")
        atomic_bytes(Path(env["HOME"]) / ".triton/archives" / name, data)


def transfer(local, remote, name, limit=MAX_JSON):
    data = bounded_read(local, name, limit)
    atomic_bytes(Path(remote) / name, data)
    require(bounded_read(remote, name, limit) == data, "result_delivery_readback_failed")


def transfer_available(local, remote, names):
    """一个文件交付失败也继续交付其他已完成文件，最后统一失败。"""
    failed = False
    for name in names:
        path = Path(local) / name
        try:
            if path.exists() or path.is_symlink():
                transfer(local, remote, name, MAX_LOG if name.endswith(".log") else MAX_JSON)
        except (Rejected, OSError):
            failed = True
    require(not failed, "result_delivery_failed")


def finish_process(local, remote, completion, instance, side, round_index, status):
    """完成记录写入失败也尝试交付已完成的日志和原始数据。"""
    completion["processes"].append({"instance": instance, "side": side, "round": round_index, "status": status})
    stem = f"{instance}.{side}.r{round_index}"
    try:
        write_json(Path(local) / "completion.json", completion)
    finally:
        transfer_available(local, remote, [stem + ".log", stem + ".jsonl", "completion.json"])


def check_staged_suite(staging, request):
    entries = load_json(Path(staging) / "suite_files.json")
    require(digest(canonical(entries)) == request["suite_sha256"], "staged_suite_identity")
    for entry in entries:
        path = PurePosixPath(entry["path"])
        require(not path.is_absolute() and ".." not in path.parts, "staged_suite_path")
        data = bounded_read(Path(staging) / "suite" / path.parent, path.name, MAX_LOG)
        require(digest(data) == entry["sha256"], "staged_suite_digest")
    require(
        digest(bounded_read(Path(staging) / "suite", "ci_manifest.json")) == request["manifest_sha256"],
        "staged_manifest_digest")


def execute(args):
    request = check_request(load_json(Path(args.staging) / "request.json"))
    verify_local_control(request, args.repository)
    check_staged_suite(args.staging, request)
    require(os.environ.get("BOARD_TYPE") == request["board"], "wrong_board")
    require(os.environ.get("MODEL_OP_IMAGE") == request["image"], "image_identity_mismatch")
    require(not any(key in os.environ for key in ("GH_TOKEN", "GITHUB_TOKEN", "CODE_TOKEN", "AONE_TOKEN")),
            "pod_must_not_receive_credentials")
    root = Path(os.path.abspath(args.local_root))
    require(str(root) == "/workspace/model-op-perf", "build_must_be_fixed_pod_local")
    # pod 内以 root 运行、runner 容器以非 root 读取 NAS 交接目录：新建目录与文件必须全局可读，不受镜像 umask 影响。
    os.umask(0o022)
    require(not root.exists(), "local_run_already_exists")
    root.mkdir(parents=True)
    results = root / "results"
    results.mkdir()
    remote = Path(args.results)
    expected_suffix = f"/{request['run_id']}/{request['run_attempt']}/{request['board']}"
    require(str(remote) == "/mnt/wl_nas/devops/model-op-perf" + expected_suffix, "result_directory_scope")
    remote.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 300 * 60
    completion = {
        "schema_version": 1, "request_id": request["request_id"], "processes": [], "status": "failed", "error": None
    }
    write_json(results / "request.json", request)
    transfer(results, remote, "request.json")
    contexts = {}
    archives = load_json(Path(args.staging) / "archives.json")
    try:
        for side, field in (("OLD", "base_sha"), ("NEW", "head_sha")):
            side_root = root / side
            side_root.mkdir()
            source = side_root / "source"
            archive_path = Path(args.staging) / (side + ".tar")
            archive_data = bounded_read(archive_path.parent, archive_path.name, 1024 * 1024 * 1024)
            require(
                archives[side]["source_sha"] == request[field]
                and digest(archive_data) == archives[side]["archive_sha256"] == request["source_archive_sha256"][side],
                "source_archive_identity")
            extract_source(archive_path, source)
            env = isolated_environment(side_root)
            # push 调试路径的测量进程记录完整异常；评论触发的正式路径仍只保留脱敏原因码。
            if request["event_name"] == "push":
                env["MODEL_OP_TRACEBACK"] = "1"
            seed_llvm(source, env, args.shared_archives)
            venv = side_root / "venv"
            build_started = time.monotonic()
            venv_log = side + ".venv.log"
            try:
                rc = run_process([sys.executable, "-I", "-m", "venv", "--system-site-packages",
                                  str(venv)], side_root, env, results / venv_log, 300, deadline)
            finally:
                transfer_available(results, remote, [venv_log])
            require_succeeded(rc, results / venv_log, "venv_failed")
            python = venv / "bin/python"
            env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "/usr/bin:/bin")
            env["VIRTUAL_ENV"] = str(venv)
            wheel_dir = side_root / "wheels"
            wheel_dir.mkdir()
            # 与 integration-tests-ppu.yml 相同：先安装 python/requirements.txt（覆盖 pyproject 声明的构建依赖，由测试
            # 校验），再做不启用隔离的构建；只有这一步访问 pip 源。
            dependency_log = side + ".dependencies.log"
            try:
                rc = install_dependencies(python, source / "python" / "requirements.txt", side_root,
                                          dependency_environment(env), results / dependency_log, deadline)
            finally:
                transfer_available(results, remote, [dependency_log])
            require_succeeded(rc, results / dependency_log, "build_dependencies_install_failed")
            build_log = side + ".build.log"
            try:
                rc = run_process([
                    str(python), "-I", "-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
                    "--wheel-dir",
                    str(wheel_dir),
                    str(source)
                ], source, env, results / build_log, 5400 - (time.monotonic() - build_started), deadline)
            finally:
                if (results / build_log).exists():
                    transfer(results, remote, build_log, MAX_LOG)
            require_succeeded(rc, results / build_log, "wheel_build_failed")
            wheels = list(wheel_dir.glob("*.whl"))
            require(len(wheels) == 1, "expected_one_wheel")
            wheel = wheels[0]
            wheel_data = bounded_read(wheel.parent, wheel.name, 1024 * 1024 * 1024)
            wheel_sha = digest(wheel_data)
            install_log = side + ".install.log"
            try:
                rc = run_process([
                    str(python), "-I", "-m", "pip", "install", "--no-index", "--no-deps", "--ignore-installed",
                    str(wheel)
                ], side_root, env, results / install_log, 5400 - (time.monotonic() - build_started), deadline)
            finally:
                transfer_available(results, remote, [install_log])
            require_succeeded(rc, results / install_log, "wheel_install_failed")
            identity = {
                "schema_version": 1, "request_id": request["request_id"], "side": side, "source_sha": request[field],
                "wheel_sha256": wheel_sha, "wheel": str(wheel), "venv": str(venv), "source_archive_sha256":
                archives[side]["archive_sha256"]
            }
            identity_path = side_root / "identity.json"
            write_json(identity_path, identity)
            contexts[side] = (side_root, python, env, identity_path)
        failed = []
        for round_index, sides in enumerate(ORDER, 1):
            for side in sides:
                for instance in INSTANCES:
                    verify_local_control(request, args.repository)
                    check_staged_suite(args.staging, request)
                    side_root, python, env, identity_path = contexts[side]
                    stem = f"{instance}.{side}.r{round_index}"
                    measurement = Path(args.repository) / SUITE / "measurement.py"
                    output = results / (stem + ".jsonl")
                    log = results / (stem + ".log")
                    status = "failed"
                    try:
                        rc = run_process([
                            str(python), "-I",
                            str(measurement), "--control",
                            str(Path(args.repository) / CONTROLLER), "--suite",
                            str(Path(args.staging) / "suite"), "--request",
                            str(Path(args.staging) / "request.json"), "--identity",
                            str(identity_path), "--instance", instance, "--side", side, "--round",
                            str(round_index), "--output",
                            str(output)
                        ], side_root, env, log, 300, deadline)
                        require_succeeded(rc, log, "measurement_failed")
                        status = "succeeded"
                    except Rejected:
                        # push 调试路径跑完全部进程再失败，一次冒烟暴露所有实例的问题；正式路径首个失败即停。
                        if request["event_name"] != "push":
                            raise
                        failed.append(stem)
                    finally:
                        finish_process(results, remote, completion, instance, side, round_index, status)
        if failed:
            print("model-op-perf: measurement_failed processes: " + ", ".join(failed), file=sys.stderr)
            raise Rejected("measurement_failed")
        completion["status"] = "succeeded"
    except (Rejected, OSError, ValueError, KeyError, tarfile.TarError) as exc:
        completion["error"] = str(exc) if isinstance(exc, Rejected) else "execution_io_or_protocol_failed"
        raise Rejected(completion["error"]) from exc
    finally:
        write_json(results / "completion.json", completion)
        transfer(results, remote, "completion.json")


DEFAULT_CASES = {
    "matmul_kernel_triton_basic": {
        "dtype": "fp16", "test": {"M": 2048, "N": 2048, "K": 2048}, "tiling": {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8,
            "num_stages": 3, "ACTIVATION": ""
        }, "correctness": {"seed": 42, "atol": 0.08, "rtol": 0.0}, "scope": "preallocated_direct_kernel_launch"
    },
    "rms_norm_kernel_triton_vllm": {
        "dtype": "fp16", "test": {"batch_size": 64, "hidden_size": 4096, "eps":
                                  1e-06}, "tiling": {"BLOCK_SIZE": 1024, "num_warps": 4}, "correctness":
        {"seed": 42, "atol": 0.01, "rtol": 0.01}, "scope": "original_wrapper_including_output_allocation"
    },
    "attn_bwd_triton_basic": {
        "dtype": "fp16", "test": {"Z": 4, "H": 32, "N_CTX": 1024, "HEAD_DIM": 64, "causal": True}, "tiling":
        {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32, "num_warps": 4, "num_stages": 2},
        "correctness": {"seed": 42, "atol": 0.02, "rtol": 0.02}, "scope": "original_wrapper_including_output_allocation"
    },
    "attn_fwd_aiu_triton_basic": {
        "dtype": "fp16", "test": {"Z": 4, "H": 32, "N_CTX": 512, "HEAD_DIM": 64, "causal":
                                  False}, "tiling": {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 2},
        "correctness": {"seed": 42, "atol": 0.03, "rtol": 0.0}, "scope": "preallocated_direct_kernel_launch"
    },
    "attn_fwd_triton_basic": {
        "dtype": "fp16", "test": {"Z": 4, "H": 32, "N_CTX": 1024, "HEAD_DIM": 64, "causal": False}, "tiling":
        {"BLOCK_M": 64, "BLOCK_N": 32, "warp_specialize": False, "num_warps": 4, "num_stages":
         2}, "correctness": {"seed": 42, "atol": 0.03, "rtol": 0.0}, "scope": "preallocated_direct_kernel_launch"
    },
    "block_scale_fp4_matmul_aiu_triton_basic": {
        "dtype": "mxfp4", "test": {"M": 1024, "N": 1024, "K": 1024}, "tiling":
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "num_warps": 4, "num_stages":
         3}, "correctness": {"seed": 42, "atol": 0.1, "rtol": 0.02}, "scope": "preallocated_direct_kernel_launch"
    },
    "block_scale_fp4_matmul_reshape_aiu_triton_basic": {
        "dtype": "mxfp4", "test": {"M": 1024, "N": 1024, "K": 1024}, "tiling": {
            "BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_SIZE_M": 32, "USE_2D_SCALE_LOAD": True, "num_warps":
            4, "num_stages": 2
        }, "correctness": {"seed": 42, "atol": 0.1, "rtol": 0.02}, "scope": "preallocated_direct_kernel_launch"
    },
    "block_scale_fp4_matmul_triton_basic": {
        "dtype": "mxfp4", "test": {"M": 2048, "N": 2048, "K": 2048}, "tiling":
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "num_warps": 4, "num_stages":
         3}, "correctness": {"seed": 42, "atol": 0.1, "rtol": 0.02}, "scope": "preallocated_direct_kernel_launch"
    },
    "bmm_kernel_triton_vllm": {
        "dtype": "fp16", "test": {"B": 4, "M": 1024, "N": 4096, "K": 4096}, "tiling":
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 2}, "correctness":
        {"seed": 42, "atol": 0.1, "rtol": 0.1}, "scope": "original_wrapper_including_output_allocation"
    },
    "causal_conv1d_fwd_kernel_triton_sglang": {
        "dtype": "bf16", "test": {"batch": 4, "dim": 64, "seqlen": 8, "width":
                                  4}, "tiling": {"num_warps": 2, "num_stages": 1}, "correctness":
        {"seed": 42, "atol": 0.05, "rtol": 0.05}, "scope": "original_wrapper_including_output_allocation"
    },
    "chunk_fwd_kernel_h_reduction_triton_fla": {
        "dtype": "fp32", "test": {"B": 4, "T": 2048, "H": 16, "K": 128, "V":
                                  128}, "tiling": {"BK": 16, "BV": 32, "num_warps": 2, "num_stages": 2}, "correctness":
        {"seed": 42, "atol": 1e-05, "rtol": 0.001}, "scope": "preallocated_direct_kernel_launch"
    },
    "chunk_local_cumsum_scalar_kernel_triton_fla": {
        "dtype": "fp32", "test": {"B": 1, "T": 8192, "H": 96, "BT": 64}, "tiling": {"num_warps": 1}, "correctness":
        {"seed": 42, "atol": 1e-05, "rtol": 1e-05}, "scope": "original_wrapper_including_output_allocation"
    },
    # chunk_size=256 时 intra 块内 256 项 fp16 dot 累加；收录测试容差按 chunk=16 小形状验证，PPU 上尾部差 ~0.013，atol 放宽到 0.02。
    "chunk_scan_fwd_kernel_triton_vllm": {
        "dtype": "fp16", "test":
        {"batch": 1, "seqlen": 2048, "nheads": 128, "headdim": 64, "chunk_size": 256, "dstate":
         128}, "tiling": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 2},
        "correctness": {"seed": 42, "atol": 0.02, "rtol": 0.01}, "scope": "original_wrapper_preallocated_output"
    },
    "elementwise_mul_kernel_triton_fla": {
        "dtype": "bf16", "test": {"N": 4194304, "D": 4096}, "tiling": {"num_warps": 1}, "correctness":
        {"seed": 42, "atol": 0.01, "rtol": 0.01}, "scope": "preallocated_direct_kernel_launch"
    },
    "fused_add_rms_norm_forward_kernel_triton_liger": {
        "dtype": "bf16", "test": {"batch_size": 1024, "hidden_size": 4096}, "tiling": {"num_warps": 1}, "correctness":
        {"seed": 42, "atol": 0.2, "rtol": 0.02}, "scope": "original_wrapper_including_output_allocation"
    },
    "fused_moe_kernel_triton_vllm": {
        "dtype": "fp16", "test":
        {"num_tokens": 1, "hidden_dim": 4096, "intermediate_dim": 28672, "num_experts": 8, "top_k": 2}, "tiling": {
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages":
            3
        }, "correctness": {"seed": 42, "atol": 0.01, "rtol": 0.01}, "scope": "preallocated_direct_kernel_launch"
    },
    "fused_recurrent_gated_delta_rule_fwd_kernel_triton_vllm": {
        "dtype": "bf16", "test": {"B": 128, "H": 16, "K": 128, "T": 1, "V":
                                  128}, "tiling": {"BV": 8, "num_warps": 1, "num_stages": 1}, "correctness":
        {"seed": 42, "atol": 0.02, "rtol": 0.02}, "scope": "original_wrapper_including_output_allocation"
    },
    "fwd_kernel_triton_sglang_extend_attention": {
        "dtype": "bf16", "test": {"B": 32, "H_Q": 64, "H_KV": 8, "D": 128, "ext": 512, "pref":
                                  0}, "tiling": {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 1},
        "correctness": {"seed": 42, "atol": 0.05, "rtol": 0.02}, "scope": "original_wrapper_preallocated_output"
    },
    "kernel_paged_attention_2d_triton_vllm": {
        "dtype": "fp16", "test":
        {"batch": 16, "seq_len": 512, "head_dim": 128, "num_heads": 32, "num_kv_heads": 8, "page_size":
         16}, "tiling": {"BLOCK_SIZE": 16, "num_warps": 1}, "correctness": {"seed": 42, "atol": 0.01, "rtol": 0.01},
        "scope": "original_wrapper_preallocated_output"
    },
    "layer_norm_backward_kernel_triton_liger": {
        "dtype": "bf16", "test": {"D": 4096, "G": "NA", "T": 1024}, "tiling": {"num_warps": 8}, "correctness":
        {"seed": 42, "atol": 0.02, "rtol": 0.02}, "scope": "original_wrapper_including_output_allocation"
    },
    "masked_compaction_triton_triton_kernels": {
        "dtype": "fp32", "test": {"B": 8192, "K": 4, "n_words": 4}, "tiling": {"num_warps": 1}, "correctness":
        {"seed": 42, "atol": 0.0, "rtol": 0.0}, "scope": "preallocated_direct_kernel_launch"
    },
    "matmul_aiu_kernel_triton_basic": {
        "dtype": "fp16", "test": {"M": 1024, "N": 1024, "K": 1024}, "tiling": {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8,
            "num_stages": 3
        }, "correctness": {"seed": 42, "atol": 0.01, "rtol": 0.0}, "scope": "preallocated_direct_kernel_launch"
    },
    "matmul_kernel_descriptor_persistent_triton_basic": {
        "dtype": "fp16", "test": {"M": 2048, "N": 2048, "K": 2048}, "tiling": {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "EPILOGUE_SUBTILE": True,
            "WARP_SPECIALIZE": False, "FLATTEN": True, "num_warps": 4, "num_stages": 2
        }, "correctness": {"seed": 42, "atol": 0.08, "rtol": 0.0}, "scope": "preallocated_direct_kernel_launch"
    },
    "mean_kernel_triton_vllm": {
        "dtype": "fp16", "test": {"D0": 1024, "D1": 4096, "D2": 1, "dim":
                                  0}, "tiling": {"BLOCK_SIZE": 128, "num_warps": 1}, "correctness":
        {"seed": 42, "atol": 0.01, "rtol": 0.01}, "scope": "original_wrapper_including_output_allocation"
    },
    "parallel_nsa_fwd_kernel_triton_fla": {
        "dtype": "bf16", "test": {"B": 1, "H": 1, "HQ": 32, "K": 128, "V": 128, "S": 16, "T": 8192, "BS":
                                  64}, "tiling": {"BV": 16, "num_warps": 1, "num_stages": 1}, "correctness":
        {"seed": 42, "atol": 0.06, "rtol": 0.01, "lse_atol": 0.01, "lse_rtol":
         0.001}, "scope": "preallocated_direct_kernel_launch"
    },
    "softmax_single_block_forward_kernel_triton_liger": {
        "dtype": "bf16", "test": {"M": 1024, "N": 4096}, "tiling": {"num_warps": 4}, "correctness":
        {"seed": 42, "atol": 0.05, "rtol": 0.05}, "scope": "original_wrapper_including_output_allocation"
    },
    "topk_backward_triton_triton_kernels": {
        "dtype": "bf16", "test": {"n_rows": 1024, "n_expts": 128, "k": 4, "apply_softmax": True}, "tiling":
        {"num_warps": 1}, "correctness": {"seed": 42, "atol": 0.01, "rtol":
                                          0.01}, "scope": "preallocated_direct_kernel_launch"
    },
    "triton_rope_triton_liger": {
        "dtype": "bf16", "test": {"B": 1, "D": 128, "H": 32, "T": 1024}, "tiling": {"num_warps": 1}, "correctness":
        {"seed": 42, "atol": 0.1, "rtol": 1e-05}, "scope": "original_wrapper_preallocated_output"
    },
}
TIMING = {
    "helper": "torch_event_v1", "prewarm": 5, "warmup_ms": 25, "rep_ms": 100, "min_samples": 20, "max_attempts": 2,
    "max_samples": 10000, "cache_clear":
    {"method": "torch_zero_uint8_before_each_sample", "bytes": 268435456, "included_in_timed_region":
     False}, "unit": "us", "std": "sample_ddof_1"
}
RECORD_KEYS = {
    "schema_version", "request_id", "instance", "dtype", "test", "tiling", "side", "round", "attempt", "correctness",
    "status", "scope", "timing", "raw_samples_us", "p50_us", "mean_us", "std_us", "n", "cv", "provenance"
}


def finite_number(value):
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def sample_stats(samples):
    try:
        result = {
            "n": len(samples), "p50_us": statistics.median(samples) if samples else None, "mean_us":
            statistics.mean(samples) if samples else None, "std_us":
            statistics.stdev(samples) if len(samples) > 1 else None, "cv":
            statistics.stdev(samples) / statistics.mean(samples) if len(samples) > 1 else None
        }
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise Rejected("invalid_sample_statistics") from exc
    require(all(value is None or finite_number(value) for value in result.values()), "nonfinite_statistics")
    return result


def validate_record(record, request, key, attempt):
    require(isinstance(record, dict) and set(record) == RECORD_KEYS, "record_fields")
    instance, side, _round_index = key
    case = DEFAULT_CASES[instance]
    require(type(record["schema_version"]) is int and record["schema_version"] == 1, "record_schema")
    require(record["request_id"] == request["request_id"], "record_request")
    require((record["instance"], record["side"], record["round"]) == key and type(record["round"]) is int,
            "record_process_identity")
    require(type(record["attempt"]) is int and record["attempt"] == attempt, "record_attempt")
    require(
        record["dtype"] == case["dtype"] and canonical(record["test"]) == canonical(case["test"])
        and canonical(record["tiling"]) == canonical(case["tiling"]), "record_case")
    require(record["scope"] == case["scope"] and canonical(record["timing"]) == canonical(TIMING), "record_timing")
    require(record["correctness"] == "passed", "correctness_failed_or_skipped")
    require(record["status"] in {"ok", "insufficient_samples"}, "measurement_status")
    samples = record["raw_samples_us"]
    require(isinstance(samples, list) and len(samples) <= TIMING["max_samples"], "sample_limit")
    require(all(finite_number(value) and value > 0 for value in samples), "invalid_sample")
    stats = sample_stats(samples)
    try:
        elapsed_us = math.fsum(samples)
    except OverflowError as exc:
        raise Rejected("nonfinite_sampling_budget") from exc
    budget_us = TIMING["rep_ms"] * 1000.0
    # sub-10us 内核在 max_samples 截断后总时长可低于 rep 预算；两种完成条件之一即可。
    require(
        elapsed_us >= budget_us or math.isclose(elapsed_us, budget_us, rel_tol=1e-12, abs_tol=1e-6)
        or len(samples) == TIMING["max_samples"], "sampling_budget_incomplete")
    require(type(record["n"]) is int and record["n"] == len(samples), "sample_count_mismatch")
    for field in ("p50_us", "mean_us", "std_us", "cv"):
        if stats[field] is None:
            require(record[field] is None, "unexpected_statistic")
        else:
            require(
                finite_number(record[field])
                and math.isclose(record[field], stats[field], rel_tol=1e-12, abs_tol=1e-12), "statistic_mismatch")
    require((record["status"] == "ok") == (len(samples) >= TIMING["min_samples"]), "sample_status_mismatch")
    provenance = record["provenance"]
    require(isinstance(provenance, dict), "provenance_fields")
    require(provenance.get("source_archive_sha256") == request["source_archive_sha256"][side], "provenance_archive")
    expected_sha = request["base_sha"] if side == "OLD" else request["head_sha"]
    for field, value in (("source_sha", expected_sha), ("control_sha", request["control_sha"]),
                         ("suite_sha256", request["suite_sha256"]), ("manifest_sha256", request["manifest_sha256"]),
                         ("image", request["image"]), ("board", request["board"])):
        require(provenance.get(field) == value, "provenance_request_mismatch")
    require(re.fullmatch(r"3\.12\.\d+", provenance["python"]), "python_version")
    require(re.fullmatch(r"2\.14\.\d+[A-Za-z0-9_.+!-]*", provenance["torch"]), "torch_version")
    require(
        provenance["sdk"] == "2.2.2" and provenance["event_backend"] == "torch.cuda"
        and provenance["sdk_source"] == "deployment_verified_image_contract", "environment_protocol")
    require(type(provenance["device_index"]) is int and provenance["device_index"] == 0, "device_index")
    for field in ("device_fingerprint", "wheel_sha256", "extension_sha256", "source_archive_sha256"):
        require(isinstance(provenance[field], str) and DIGEST.fullmatch(provenance[field]), "provenance_digest")
    expected_root = f"/workspace/model-op-perf/{side}/venv/"
    for field in ("triton_file", "extension_file", "distribution_root"):
        require(
            isinstance(provenance[field], str) and provenance[field].startswith(expected_root)
            and ".." not in PurePosixPath(provenance[field]).parts, "distribution_path")
    require(
        set(provenance) == {
            "source_sha", "control_sha", "suite_sha256", "manifest_sha256", "image", "board", "python", "torch", "sdk",
            "sdk_source", "event_backend", "device_index", "device_fingerprint", "wheel_sha256", "extension_sha256",
            "source_archive_sha256", "triton_file", "extension_file", "distribution_root"
        }, "provenance_fields")
    return record


def parse_process(data, request, key):
    lines = data.splitlines()
    require(1 <= len(lines) <= 2 and all(lines), "process_record_count")
    records = [validate_record(parse_json(line), request, key, index) for index, line in enumerate(lines, 1)]
    if len(records) == 2:
        require(records[0]["status"] == "insufficient_samples", "unnecessary_retry_or_best_pick")
        require(records[0]["provenance"] == records[1]["provenance"], "retry_identity_changed")
    require(records[-1]["status"] == "ok", "insufficient_samples")
    return records


def expected_processes():
    return {(instance, side, round_index)
            for instance in INSTANCES
            for side in ("OLD", "NEW")
            for round_index in range(1, 4)}


def expected_logs():
    names = {f"{instance}.{side}.r{round_index}.log" for instance, side, round_index in expected_processes()}
    return names | {
        side + suffix
        for side in ("OLD", "NEW")
        for suffix in (".build.log", ".install.log", ".venv.log", ".dependencies.log")
    }


def log_metadata(root):
    """只公开静态日志名、字节数和摘要，不公开候选日志正文或私有 NAS 路径。"""
    result = []
    for name in sorted(expected_logs()):
        try:
            data = bounded_read(root, name, MAX_LOG)
        except FileNotFoundError:
            continue
        result.append({"name": name, "bytes": len(data), "sha256": digest(data)})
    return result


def reconcile(root, request, artifact_dir):
    directory = open_directory(root)
    try:
        names = set(os.listdir(directory))
        # 每实例每轮每侧一对 jsonl+log，另加六个环境日志与 request/completion；上限仍防目录滥用。
        limit = 2 * len(expected_processes()) + 16
        require(len(names) <= limit, "incoming_file_count_limit")
        total = 0
        for name in names:
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "incoming_special_file")
            total += info.st_size
        require(total <= MAX_TOTAL and len(names) <= limit, "incoming_total_limit")
    finally:
        os.close(directory)
    expected = expected_processes()
    stems = {f"{instance}.{side}.r{round_index}" for instance, side, round_index in expected}
    allowed = {stem + suffix for stem in stems for suffix in (".jsonl", ".log")}
    allowed |= expected_logs()
    allowed |= {"request.json", "completion.json"}
    require(names <= allowed, "unexpected_result_file")
    require(canonical(load_json(Path(root) / "request.json")) == canonical(request), "delivered_request_changed")
    completion = load_json(Path(root) / "completion.json")
    require(
        set(completion) == {"schema_version", "request_id", "processes", "status", "error"}
        and type(completion["schema_version"]) is int and completion["schema_version"] == 1
        and completion["request_id"] == request["request_id"], "completion_identity")
    processes = completion["processes"]
    require(isinstance(processes, list) and len(processes) == len(expected), "missing_processes")
    require(
        all(
            isinstance(item, dict) and set(item) == {"instance", "side", "round", "status"}
            and type(item["round"]) is int for item in processes), "completion_process_fields")
    keys = [(item["instance"], item["side"], item["round"]) for item in processes]
    require(len(set(keys)) == len(keys) and set(keys) == expected, "process_set_mismatch")
    scheduled = [(instance, side, round_index)
                 for round_index, sides in enumerate(ORDER, 1)
                 for side in sides
                 for instance in INSTANCES]
    require(keys == scheduled, "process_order_mismatch")
    require(
        completion["status"] == "succeeded" and completion["error"] is None
        and all(item["status"] == "succeeded" for item in processes), "execution_failed")
    require(expected_logs() <= names, "missing_process_logs")
    require({item["name"] for item in log_metadata(root)} == expected_logs(), "missing_process_logs")
    records = {}
    for key in sorted(expected):
        instance, side, round_index = key
        name = f"{instance}.{side}.r{round_index}.jsonl"
        data = bounded_read(root, name)
        records[key] = parse_process(data, request, key)
        atomic_bytes(Path(artifact_dir) / name, data)
    rows, environment = compare_records(records)
    return rows, environment, records


def compare_records(records):
    require(set(records) == expected_processes(), "missing_processes")
    final = [records[key][-1] for key in sorted(records)]
    fingerprints = {record["provenance"]["device_fingerprint"] for record in final}
    require(len(fingerprints) == 1, "not_same_device")
    for side in ("OLD", "NEW"):
        provenances = [record["provenance"] for record in final if record["side"] == side]
        require(all(item == provenances[0] for item in provenances), "side_installation_identity_changed")
    rows = []
    for instance in INSTANCES:
        row = {"instance": instance, "scope": DEFAULT_CASES[instance]["scope"], "correctness": "passed"}
        for side in ("OLD", "NEW"):
            samples = [records[(instance, side, round_index)][-1] for round_index in range(1, 4)]
            p50s = [record["p50_us"] for record in samples]
            row[side] = {
                "p50_us": statistics.median(p50s), "round_p50_us": p50s, "within_process_cv":
                [record["cv"] for record in samples], "cross_round_p50_cv":
                statistics.stdev(p50s) / statistics.mean(p50s)
            }
        row["speedup_old_over_new"] = row["OLD"]["p50_us"] / row["NEW"]["p50_us"]
        row["time_change_new_over_old_minus_1"] = row["NEW"]["p50_us"] / row["OLD"]["p50_us"] - 1
        require(
            finite_number(row["speedup_old_over_new"]) and finite_number(row["time_change_new_over_old_minus_1"]),
            "nonfinite_comparison")
        rows.append(row)
    return rows, final[0]["provenance"]


def render_summary(report):
    request = report["request"]
    lines = [
        "## PPU model_op 性能对比（advisory）", "", f"Base: `{request['base_sha']}`", f"Head: `{request['head_sha']}`",
        f"Control: `{request['control_sha']}`", f"Request: `{request['request_id']}`", f"Image: `{request['image']}`",
        f"设备: {request['board']}", "", "性能变化不阻断；构建、正确性、超时、完整性及交付失败会阻断。", "固定 suite 来自 base；RMSNorm 包含输出分配。", ""
    ]
    if report["errors"]:
        lines.extend(["结果：失败", "", *["- " + error for error in report["errors"]]])
    else:
        lines.extend(
            ["| 实例 | OLD μs | NEW μs | speedup OLD/NEW | 耗时变化 NEW/OLD−1 | 正确性 |", "|---|---:|---:|---:|---:|---|"])
        for row in report["rows"]:
            lines.append(f"| {row['instance']} | {row['OLD']['p50_us']:.6f} | {row['NEW']['p50_us']:.6f} | "
                         f"{row['speedup_old_over_new']:.6f} | "
                         f"{row['time_change_new_over_old_minus_1'] * 100:+.3f}% | passed |")
        lines.append("")
        for row in report["rows"]:
            for side in ("OLD", "NEW"):
                cv = ", ".join(f"{value:.6f}" for value in row[side]["within_process_cv"])
                lines.append(f"- {row['instance']} {side}：进程内 CV [{cv}]；"
                             f"跨轮 p50 CV {row[side]['cross_round_p50_cv']:.6f}")
        environment = report["environment"]
        lines.append(f"- Python {environment['python']}，Torch {environment['torch']}，SDK 镜像契约 {environment['sdk']}"
                     "（未单独探测运行时 SDK 版本）；"
                     f"设备指纹 `{environment['device_fingerprint']}`")
    return "\n".join(lines) + "\n"


def raw_names():
    return {
        f"{instance}.{side}.r{round_index}.jsonl": (instance, side, round_index)
        for instance, side, round_index in expected_processes()
    }


REPORT_OUTPUTS = {"summary.txt", "comparison.csv", "junit.xml", "process.log"}
PROTOCOL_ERRORS = (Rejected, OSError, KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError)


def report_outputs(result, delivered):
    csv_stream = io.StringIO()
    writer = csv.writer(csv_stream)
    writer.writerow([
        "instance", "old_us", "new_us", "speedup_old_over_new", "time_change_new_over_old_minus_1",
        "old_within_process_cv", "new_within_process_cv", "old_cross_round_cv", "new_cross_round_cv"
    ])
    for row in result["rows"]:
        writer.writerow([
            row["instance"], row["OLD"]["p50_us"], row["NEW"]["p50_us"], row["speedup_old_over_new"],
            row["time_change_new_over_old_minus_1"],
            json.dumps(row["OLD"]["within_process_cv"]),
            json.dumps(row["NEW"]["within_process_cv"]), row["OLD"]["cross_round_p50_cv"],
            row["NEW"]["cross_round_p50_cv"]
        ])
    suite = ET.Element("testsuite", name="ppu-model-op-perf", tests="2", failures="2" if result["errors"] else "0")
    for instance in INSTANCES:
        case = ET.SubElement(suite, "testcase", name=instance, classname="model_op")
        if result["errors"]:
            ET.SubElement(case, "failure", message=";".join(result["errors"]))
    # 只生成静态过程信息及18候选日志的metadata；永不复制其正文。
    lines = ["status=" + result["status"], *result["errors"], "candidate_log_content=private_nas_only"]
    for item in result["private_log_metadata"]:
        lines.append(f"private_log={item['name']} bytes={item['bytes']} sha256={item['sha256']}")
    for name, (instance, side, round_index) in sorted(raw_names().items()):
        lines.append(f"instance={instance} side={side} round={round_index} validated_raw_delivered={name in delivered}")
    return {
        "summary.txt": render_summary(result).encode(), "comparison.csv": csv_stream.getvalue().encode(), "junit.xml":
        ET.tostring(suite, encoding="utf-8", xml_declaration=True), "process.log": ("\n".join(lines) + "\n").encode()
    }


RESULT_VISIBILITY_TIMEOUT = 300
RESULT_VISIBILITY_POLL = 15


def wait_for_results(results, cluster_status, limit=RESULT_VISIBILITY_TIMEOUT, pause=RESULT_VISIBILITY_POLL):
    """runner 侧 NFS 客户端对 action 刚预建的交接目录有属性缓存：pod 新建的结果子目录及其文件在 pod 结束后数十秒内
    可能不可见，而对账步骤紧随 pod 结束运行。对账前有界等待 completion.json 可读；cluster 未成功时该文件可能永远
    不出现，只等两个周期让已交付的文件可见。等待过程写到 stderr，便于从 job 日志判断可见性。"""
    budget = limit if cluster_status == "succeeded" else min(limit, 2 * pause)
    waited = 0
    while True:
        try:
            bounded_read(results, "completion.json")
            return waited
        except OSError as exc:
            reason = type(exc).__name__
        if waited >= budget:
            print(f"results still unreadable after {waited}s: {reason}", file=sys.stderr, flush=True)
            return waited
        print(f"results not visible yet ({reason}); waited {waited}s of {budget}s", file=sys.stderr, flush=True)
        time.sleep(pause)
        waited += pause


def current_request(request):
    require(
        request["run_id"] == os.environ["GITHUB_RUN_ID"] and request["run_attempt"] == os.environ["GITHUB_RUN_ATTEMPT"],
        "request_attempt_missing_Re-run all jobs")
    require(request["repository"] == os.environ["GITHUB_REPOSITORY"], "request_repository_changed")


def report(args):
    request = check_request(load_json(args.request))
    verify_local_control(request, args.repository)
    if "GITHUB_RUN_ID" in os.environ:
        current_request(request)
    output = Path(args.output)
    require(not output.exists(), "report_directory_exists")
    output.mkdir(parents=True)
    result = {
        "schema_version": 1, "request": request, "rows": [], "environment": None, "errors": [],
        "performance_advisory_only": True, "status": "failed", "private_log_metadata": [], "delivery":
        {"files": {}, "missing": sorted(REPORT_OUTPUTS | set(raw_names()))}
    }

    def error(code):
        if code not in result["errors"]:
            result["errors"].append(code)

    # 先留下失败哨兵；后续任何异常都不能遗留提前写入的成功JSON。
    try:
        write_json(output / "report.json", {**result, "errors": ["report_delivery_incomplete"]})
    except PROTOCOL_ERRORS:
        error("report_json_write_failed")
    try:
        # 仅 CI 内等待：本地调用 report 时结果目录已在手边，不必承担 NAS 可见性延迟。
        if "GITHUB_RUN_ID" in os.environ:
            wait_for_results(args.results, args.cluster_status)
        result["rows"], result["environment"], _ = reconcile(args.results, request, output)
        result["private_log_metadata"] = log_metadata(args.results)
        require({item["name"] for item in result["private_log_metadata"]} == expected_logs(), "missing_process_logs")
        require(args.cluster_status == "succeeded", "cluster_not_succeeded")
    except PROTOCOL_ERRORS as exc:
        result["private_log_metadata"] = []
        error(str(exc) if isinstance(exc, Rejected) else "result_read_or_protocol_failed")
        # staging或cluster未运行也尝试交付合法partial，不依赖cluster准入。
        for name, key in sorted(raw_names().items()):
            try:
                data = bounded_read(args.results, name)
                parse_process(data, request, key)
            except PROTOCOL_ERRORS:
                continue
            try:
                atomic_bytes(output / name, data)
            except PROTOCOL_ERRORS:
                error("partial_raw_delivery_failed")
        for name in sorted(expected_logs()):
            try:
                data = bounded_read(args.results, name, MAX_LOG)
                result["private_log_metadata"].append({"name": name, "bytes": len(data), "sha256": digest(data)})
            except PROTOCOL_ERRORS:
                continue
    delivered = {}
    for name, key in sorted(raw_names().items()):
        try:
            data = bounded_read(output, name)
            parse_process(data, request, key)
            delivered[name] = digest(data)
        except FileNotFoundError:
            continue
        except PROTOCOL_ERRORS:
            error("raw_delivery_readback_failed")
    if not result["errors"] and set(delivered) != set(raw_names()):
        error("raw_delivery_incomplete")

    # 无错误时生成成功候选的非JSON输出；result本身直到最终提交仍为failed。
    intended = {**result, "status": "succeeded" if not result["errors"] else "failed"}
    for name, data in report_outputs(intended, delivered).items():
        try:
            atomic_bytes(output / name, data)
            require(bounded_read(output, name, MAX_LOG) == data, "output_readback_failed_" + name.replace(".", "_"))
        except PROTOCOL_ERRORS:
            error("output_delivery_failed_" + name.replace(".", "_"))
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if "GITHUB_RUN_ID" in os.environ and not summary_path:
        error("step_summary_missing")
    last_summary = None

    def deliver_step_summary():
        nonlocal last_summary
        if not summary_path:
            return
        try:
            summary = render_summary({**result, "status": "succeeded" if not result["errors"] else "failed"}).encode()
            if summary != last_summary:
                with open(summary_path, "ab") as stream:
                    stream.write(summary)
                    stream.flush()
                    os.fsync(stream.fileno())
            path = Path(summary_path)
            require(bounded_read(path.parent, path.name, MAX_LOG).endswith(summary), "step_summary_readback_failed")
            last_summary = summary
        except PROTOCOL_ERRORS:
            error("step_summary_delivery_failed")

    deliver_step_summary()
    if result["errors"]:
        # 有界重新生成失败诊断；一个坏输出不遮蔽其余安全partial。
        for _ in range(3):
            before = list(result["errors"])
            for name, data in report_outputs(result, delivered).items():
                try:
                    atomic_bytes(output / name, data)
                    require(bounded_read(output, name, MAX_LOG) == data, "failed_output_readback")
                except PROTOCOL_ERRORS:
                    error("output_delivery_failed_" + name.replace(".", "_"))
            deliver_step_summary()
            if before == result["errors"]:
                break
    files = dict(delivered)
    before_snapshot = list(result["errors"])
    expected_outputs = report_outputs({**result, "status": "succeeded" if not result["errors"] else "failed"},
                                      delivered)
    for name, key in sorted(raw_names().items()):
        if name not in delivered:
            continue
        try:
            data = bounded_read(output, name)
            parse_process(data, request, key)
            require(digest(data) == delivered[name], "raw_delivery_changed")
        except PROTOCOL_ERRORS:
            error("raw_delivery_readback_failed")
    for name in sorted(REPORT_OUTPUTS):
        try:
            data = bounded_read(output, name, MAX_LOG)
            require(data == expected_outputs[name], "output_delivery_changed")
            files[name] = digest(data)
        except PROTOCOL_ERRORS:
            error("output_delivery_failed_" + name.replace(".", "_"))
    # 最后回读也覆盖Step Summary；晚期错误必须追加失败更正而非保留成功表。
    deliver_step_summary()
    if before_snapshot != result["errors"]:
        for _ in range(3):
            before = list(result["errors"])
            for name, data in report_outputs(result, delivered).items():
                try:
                    atomic_bytes(output / name, data)
                    require(bounded_read(output, name, MAX_LOG) == data, "failed_output_readback")
                    files[name] = digest(data)
                except PROTOCOL_ERRORS:
                    error("output_delivery_failed_" + name.replace(".", "_"))
            deliver_step_summary()
            if before == result["errors"]:
                break
    result["delivery"] = {"files": files, "missing": sorted((REPORT_OUTPUTS | set(raw_names())) - set(files))}
    if not result["errors"]:
        result["status"] = "succeeded"
    try:
        # 成功提交在全部必需输出及Step Summary完成且回读之后。
        write_json(output / "report.json", result)
        require(canonical(load_json(output / "report.json")) == canonical(result), "report_json_readback_failed")
    except PROTOCOL_ERRORS:
        result["status"] = "failed"
        error("report_json_delivery_failed")
        # rename后的fsync失败同样撤回成功候选，并尽力更新失败输出及manifest。
        for _ in range(3):
            before = list(result["errors"])
            for name, data in report_outputs(result, delivered).items():
                try:
                    atomic_bytes(output / name, data)
                    require(bounded_read(output, name, MAX_LOG) == data, "failed_output_readback")
                    files[name] = digest(data)
                except PROTOCOL_ERRORS:
                    error("output_delivery_failed_" + name.replace(".", "_"))
            deliver_step_summary()
            if before == result["errors"]:
                break
        result["delivery"] = {"files": files, "missing": sorted((REPORT_OUTPUTS | set(raw_names())) - set(files))}
        try:
            write_json(output / "report.json", result)
        except PROTOCOL_ERRORS:
            pass  # 存储持续不可写时无法保证落盘；publisher缺证仍拒绝。
    require(result["status"] == "succeeded", "comparison_failed_partial_report_delivered")


def revalidate_request(api, request):
    require(api.repository == request["repository"], "publish_repository")
    require(api.permission(request["actor"]) == request["actor_id"], "approval_permission_changed")
    main = api.main()
    require(request["control_sha"] == main, "control_main_changed_new_request_required")
    require(api.ancestor(request["base_sha"], main), "main_history_changed")
    if request["pr_number"] is not None:
        api.trusted_pr(request["pr_number"], request["head_sha"])
    else:
        require(api.ancestor(request["head_sha"], main), "manual_head_no_longer_main_history")
    if request["comment_id"] is not None:
        comment = api.call(f"/issues/comments/{request['comment_id']}")
        require(
            comment["body"] == request["approval_body"] and comment["user"]["id"] == request["actor_id"]
            and comment["created_at"] == comment["updated_at"] and comment.get("issue_url")
            == f"https://api.github.com/repos/{api.repository}/issues/{request['pr_number']}",
            "approval_comment_changed")


def validate_bundle(root, request, compare_result):
    require(compare_result in {"success", "failure", "cancelled", "skipped"}, "compare_result_protocol")
    result = load_json(Path(root) / "report.json")
    require(
        isinstance(result, dict) and type(result.get("schema_version")) is int and result["schema_version"] == 1
        and canonical(result.get("request")) == canonical(request), "publish_report_identity")
    require(
        set(result) == {
            "schema_version", "request", "rows", "environment", "errors", "performance_advisory_only", "status",
            "private_log_metadata", "delivery"
        }, "publish_report_fields")
    require(result["status"] in {"succeeded", "failed"} and result["performance_advisory_only"] is True,
            "publish_report_status")
    errors = result["errors"]
    require(
        isinstance(errors, list) and len(errors) <= 40
        and all(isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,120}", code) for code in errors)
        and (not errors) == (result["status"] == "succeeded"), "publish_report_errors")
    delivery = result["delivery"]
    allowed = REPORT_OUTPUTS | set(raw_names())
    require(
        isinstance(delivery, dict) and set(delivery) == {"files", "missing"} and isinstance(delivery["files"], dict)
        and set(delivery["files"]) <= allowed
        and all(isinstance(value, str) and DIGEST.fullmatch(value) for value in delivery["files"].values())
        and delivery["missing"] == sorted(allowed - set(delivery["files"])), "publish_delivery_manifest")
    directory = open_directory(root)
    try:
        require(set(os.listdir(directory)) == set(delivery["files"]) | {"report.json"}, "publish_bundle_file_set")
    finally:
        os.close(directory)
    data = {
        name: bounded_read(root, name, MAX_LOG if name in REPORT_OUTPUTS else MAX_JSON)
        for name in delivery["files"]
    }
    require(all(digest(value) == delivery["files"][name] for name, value in data.items()), "publish_bundle_digest")
    records = {key: parse_process(data[name], request, key) for name, key in raw_names().items() if name in data}
    metadata = result["private_log_metadata"]
    require(
        isinstance(metadata, list) and len(metadata) <= len(expected_logs()) and all(
            isinstance(item, dict) and set(item) == {"name", "bytes", "sha256"} and item["name"] in expected_logs()
            and type(item["bytes"]) is int and 0 <= item["bytes"] <= MAX_LOG and isinstance(item["sha256"], str)
            and DIGEST.fullmatch(item["sha256"])
            for item in metadata) and len({item["name"]
                                           for item in metadata}) == len(metadata), "publish_private_log_metadata")
    require(isinstance(result["rows"], list), "publish_rows")
    if result["rows"] or result["status"] == "succeeded":
        rows, environment = compare_records(records)
        require(
            canonical(rows) == canonical(result["rows"]) and canonical(environment) == canonical(result["environment"]),
            "publish_comparison_changed")
    else:
        require(result["environment"] is None, "publish_failed_environment")
    if result["status"] == "failed":
        require(compare_result != "success", "failed_report_requires_failed_compare")
    if result["status"] == "succeeded":
        require(compare_result == "success", "successful_report_requires_compare_success")
        require(not delivery["missing"] and {item["name"]
                                             for item in metadata} == expected_logs(), "publish_success_incomplete")
    expected = report_outputs(result, set(data) & set(raw_names()))
    require(all(data[name] == value for name, value in expected.items() if name in data), "publish_output_changed")
    return result


def timestamp(value):
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value), "api_timestamp")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def trusted_run(api, run, workflow_id):
    require(
        isinstance(run, dict) and type(run.get("id")) is int and run["id"] > 0 and type(run.get("workflow_id")) is int
        and run["workflow_id"] == workflow_id and workflow_id > 0 and type(run.get("run_number")) is int
        and run["run_number"] > 0 and type(run.get("run_attempt")) is int and run["run_attempt"] > 0,
        "run_identity_protocol")
    require(
        run["repository"]["full_name"] == api.repository and run["head_repository"]["full_name"] == api.repository
        and run["head_branch"] == "main" and run["path"] in {WORKFLOW, WORKFLOW + "@refs/heads/main"}
        and run["event"] in {"workflow_dispatch", "issue_comment"}, "run_trusted_workflow_source")
    timestamp(run["created_at"])
    full_sha(run["head_sha"])


def attempt_jobs(api, run, attempt):
    return api.pages(f"/actions/runs/{run['id']}/attempts/{attempt}/jobs", "jobs")


def upload_step(api, run, attempt, job_name, step_name, jobs=None):
    jobs = attempt_jobs(api, run, attempt) if jobs is None else jobs
    selected = [job for job in jobs if job.get("name") == job_name]
    require(len(selected) == 1, "trusted_uploader_job_missing")
    job = selected[0]
    require(
        job.get("run_id") == run["id"] and job.get("run_attempt") == attempt and job.get("head_sha") == run["head_sha"]
        and job.get("status") == "completed", "trusted_uploader_job_identity")
    steps = [step for step in job.get("steps", []) if step.get("name") == step_name]
    require(
        len(steps) == 1 and steps[0].get("status") == "completed" and steps[0].get("conclusion") == "success",
        "trusted_upload_step_missing")
    if job_name == "resolve":
        resolved = [step for step in job["steps"] if step.get("name") == "Resolve immutable approval"]
        require(
            job.get("conclusion") == "success" and len(resolved) == 1 and resolved[0].get("status") == "completed"
            and resolved[0].get("conclusion") == "success" and type(resolved[0].get("number")) is int
            and type(steps[0].get("number")) is int and resolved[0]["number"] < steps[0]["number"],
            "trusted_resolver_missing")
    return steps[0]


def artifact_identity(artifact, run, name, step):
    require(
        artifact.get("name") == name and type(artifact.get("id")) is int and artifact["id"] > 0
        and artifact.get("expired") is False, "artifact_missing_or_expired_new_request_required")
    origin = artifact.get("workflow_run", {})
    require(
        origin.get("id") == run["id"] and origin.get("head_branch") == "main"
        and origin.get("head_sha") == run["head_sha"], "artifact_run_identity")
    require(
        timestamp(step["started_at"]) <= timestamp(artifact["created_at"]) <= timestamp(step["completed_at"]),
        "artifact_upload_time_identity")


def frozen_requests(api, run, repository, artifacts=None):
    artifacts = api.pages(f"/actions/runs/{run['id']}/artifacts", "artifacts") if artifacts is None else artifacts
    requests = {}
    prefix = f"model-op-request-{run['id']}-"
    for artifact in artifacts:
        if not artifact.get("name", "").startswith("model-op-request-"):
            continue
        require(artifact["name"].startswith(prefix), "request_artifact_name")
        attempt = positive_id(artifact["name"][len(prefix):])
        require(attempt <= run["run_attempt"] and attempt not in requests, "request_artifact_attempt")
        step = upload_step(api, run, attempt, "resolve", "Upload frozen request")
        artifact_identity(artifact, run, prefix + str(attempt), step)
        frozen = api.download_request(artifact["id"])
        check_request(frozen)
        require(
            frozen["repository"] == api.repository and frozen["run_id"] == str(run["id"])
            and frozen["run_attempt"] == str(attempt) and frozen["control_sha"] == run["head_sha"]
            and frozen["event_name"] == run["event"], "frozen_request_run_identity")
        # seal只是内容摘要；真实性依赖固定main workflow中已核验的resolver上传来源。
        require(
            api.ancestor(frozen["control_sha"], api.main())
            and digest(git_file(repository, frozen["control_sha"], CONTROLLER)) == frozen["controller_sha256"],
            "frozen_request_control_source")
        requests[attempt] = (frozen, artifact["id"])
    return requests


def explicitly_skipped(api, run):
    jobs = attempt_jobs(api, run, run["run_attempt"])
    resolvers = [job for job in jobs if job.get("name") == "resolve"]
    return (len(resolvers) == 1 and resolvers[0].get("run_id") == run["id"]
            and resolvers[0].get("run_attempt") == run["run_attempt"] and resolvers[0].get("status") == "completed"
            and resolvers[0].get("conclusion") == "skipped")


def current_run_evidence(api, request, repository):
    require(
        os.environ.get("GITHUB_WORKFLOW_REF") == f"{api.repository}/{WORKFLOW}@refs/heads/main"
        and os.environ.get("GITHUB_WORKFLOW_SHA") == request["control_sha"], "publisher_main_workflow_required")
    run = api.call(f"/actions/runs/{request['run_id']}")
    workflow_id = run.get("workflow_id")
    trusted_run(api, run, workflow_id)
    require(
        str(run["id"]) == request["run_id"] and run["head_sha"] == request["control_sha"]
        and run["run_attempt"] == int(request["run_attempt"]), "publisher_current_run_changed")
    artifacts = api.pages(f"/actions/runs/{run['id']}/artifacts", "artifacts")
    request_name = f"model-op-request-{run['id']}-{request['run_attempt']}"
    frozen = frozen_requests(api, run, repository,
                             [artifact for artifact in artifacts if artifact.get("name") == request_name])
    approved = frozen.get(int(request["run_attempt"]))
    require(approved is not None, "request_evidence_missing_Re-run all jobs_or_new_request")
    require(
        canonical(approved[0]) == canonical(request)
        and approved[1] == positive_id(os.environ.get("REQUEST_ARTIFACT_ID")), "publisher_request_artifact_binding")
    report_id = positive_id(os.environ.get("REPORT_ARTIFACT_ID"))
    reports = [artifact for artifact in artifacts if artifact["id"] == report_id]
    require(len(reports) == 1, "report_artifact_missing")
    step = upload_step(api, run, int(request["run_attempt"]), "compare",
                       "Upload CPU regenerated report and valid partial raw records")
    artifact_identity(reports[0], run, f"model-op-report-{run['id']}-{request['run_attempt']}", step)
    return run


def latest_request(api, request, repository, current):
    runs = api.pages(f"/actions/workflows/{current['workflow_id']}/runs", "workflow_runs")
    require(any(run["id"] == current["id"] and run.get("run_number") == current["run_number"] for run in runs),
            "current_run_not_in_complete_listing")
    require(len({run.get("run_number") for run in runs}) == len(runs), "run_number_ambiguous")
    for run in runs:
        require(
            type(run.get("run_number")) is int and run["run_number"] > 0 and type(run.get("run_attempt")) is int
            and run["run_attempt"] > 0, "run_order_protocol")
        newer = run["run_number"] > current["run_number"]
        same_attempt = run["id"] == current["id"] and run["run_attempt"] > int(request["run_attempt"])
        require(not same_attempt, "stale_report_newer_attempt")
        if not newer:
            continue
        require(
            type(run.get("workflow_id")) is int and run["workflow_id"] == current["workflow_id"],
            "run_workflow_identity")
        frozen = frozen_requests(api, run, repository)
        if frozen:
            trusted_run(api, run, current["workflow_id"])
            if any(item[0]["pr_number"] == request["pr_number"] and (newer or attempt > int(request["run_attempt"]))
                   for attempt, item in frozen.items()):
                raise Rejected("stale_report_newer_frozen_request")
            # 其他PR或无PR的manual仅在真实不可变request证明归属后排除。
            require(run["run_attempt"] in frozen or explicitly_skipped(api, run),
                    "newer_attempt_request_evidence_missing_new_request_required")
        else:
            require(explicitly_skipped(api, run), "newer_run_request_evidence_missing_new_request_required")


def approval_comments(api, request, current):
    number = request["pr_number"]
    comments = api.pages(f"/issues/{number}/comments")
    for comment in comments:
        match = COMMAND.fullmatch(comment.get("body", ""))
        if match is None or comment["id"] == request["comment_id"]:
            continue
        created = timestamp(comment["created_at"])
        # manual与评论入口共享canonical PR。时间相等也保守拒绝，避免秒精度遗漏。
        cutoff = timestamp(current["created_at"])
        if request["comment_id"] is not None:
            approved = [item for item in comments if item["id"] == request["comment_id"]]
            require(len(approved) == 1, "approval_comment_missing")
            cutoff = timestamp(approved[0]["created_at"])
        if created < cutoff or comment["created_at"] != comment["updated_at"]:
            continue
        require(
            comment.get("issue_url") == f"https://api.github.com/repos/{api.repository}/issues/{number}",
            "approval_comment_pr_identity")
        try:
            author_id = api.permission(comment["user"]["login"])
        except Rejected as exc:
            if str(exc) == "unauthorized_actor":
                continue
            raise
        require(type(author_id) is int and author_id == comment["user"]["id"], "approval_comment_author_identity")
        api.trusted_pr(number, match.group(1).lower())
        raise Rejected("stale_report_newer_unfrozen_approval")
    return comments


def bot_report(comments, number):
    marker = re.compile(r"\A<!-- model-op-perf:pr=([1-9][0-9]*);run=([1-9][0-9]*);attempt=([1-9][0-9]*) -->")
    reports = [
        comment for comment in comments
        if marker.match(comment.get("body", "")) and int(marker.match(comment["body"]).group(1)) == number
        and comment["user"].get("type") == "Bot" and comment["user"].get("login") == "github-actions[bot]"
    ]
    require(len(reports) <= 1, "duplicate_bot_report")
    return reports[0]["id"] if reports else None


def comment_readback(api, comment, number, body):
    require(isinstance(comment, dict), "comment_write_protocol")
    comment_id = positive_id(comment.get("id"))
    saved = api.call(f"/issues/comments/{comment_id}")
    require(
        saved.get("id") == comment_id and saved.get("body") == body
        and saved.get("issue_url") == f"https://api.github.com/repos/{api.repository}/issues/{number}"
        and saved["user"].get("type") == "Bot" and saved["user"].get("login") == "github-actions[bot]",
        "comment_write_readback_failed")


def publish(args):
    request = check_request(load_json(args.request))
    verify_local_control(request, args.repository)
    current_request(request)
    result = validate_bundle(args.report, request, args.compare_result)
    if request["event_name"] == "push":
        # push 调试路径：结果发到调试分支对应的同仓 open PR（存在时），并标注为调试结果；
        # 不走 main 重验证链（base/head 不在 main 历史）。无 PR 时仅经 Step Summary 与 artifact 交付。
        publish_debug_pr(request, result)
        return
    api = GitHub(request["repository"], os.environ.get("GH_TOKEN"))
    revalidate_request(api, request)
    current = current_run_evidence(api, request, args.repository)
    if request["pr_number"] is None:
        return  # 无PR main历史manual仅交付artifact/Summary。
    latest_request(api, request, args.repository, current)
    comments = approval_comments(api, request, current)
    existing = bot_report(comments, request["pr_number"])
    body = f"<!-- model-op-perf:pr={request['pr_number']};run={request['run_id']};attempt={request['run_attempt']} -->\n"
    body += render_summary(result)
    # REST没有已证CAS；最终检查后新请求到达的窗口无法宣称事务原子保证。
    revalidate_request(api, request)
    latest_request(api, request, args.repository, current)
    refreshed = approval_comments(api, request, current)
    require(bot_report(refreshed, request["pr_number"]) == existing, "comment_target_changed")
    write_report(api, request["pr_number"], existing, body)


def write_report(api, number, existing, body):
    endpoint = f"/issues/{number}/comments" if existing is None else f"/issues/comments/{existing}"
    try:
        saved = api.call(endpoint, "POST" if existing is None else "PATCH", {"body": body})
    except Rejected as exc:
        # 响应歧义先回读，绝不盲重试POST而产生重复评论。
        candidates = api.pages(f"/issues/{number}/comments")
        matches = [
            comment for comment in candidates if comment.get("body") == body
            and comment["user"].get("login") == "github-actions[bot]" and comment["user"].get("type") == "Bot"
        ]
        # 未落地时把原始原因码一并带出（两者都是固定格式，不含路径）。
        require(
            len(matches) == 1 and (existing is None or matches[0]["id"] == existing),
            f"comment_write_ambiguous_after_{exc}")
        saved = matches[0]
    require(
        isinstance(saved, dict) and saved.get("body") == body and (existing is None or saved.get("id") == existing),
        "comment_write_response")
    comment_readback(api, saved, number, body)


def publish_debug_pr(request, result):
    token = os.environ.get("GH_TOKEN")
    if not token:
        return
    api = GitHub(request["repository"], token)
    owner = request["repository"].split("/")[0]
    pulls = api.call(f"/pulls?state=open&head={owner}:{DEBUG_BRANCH}&base=main&per_page=100")
    require(isinstance(pulls, list) and len(pulls) <= 1, "debug_pull_request_ambiguous")
    if not pulls:
        return
    pull = pulls[0]
    number = pull.get("number")
    # 评论只允许挂在本次 push 的 head 上，PR 已前移则 fail-closed（由更新的 run 负责发布）。
    require(
        type(number) is int and number > 0 and pull.get("head", {}).get("ref") == DEBUG_BRANCH
        and pull.get("base", {}).get("ref") == "main"
        and str(pull.get("head", {}).get("sha", "")).lower() == request["head_sha"], "debug_pull_request_head_mismatch")
    existing = bot_report(api.pages(f"/issues/{number}/comments"), number)
    body = (f"<!-- model-op-perf:pr={number};run={request['run_id']};attempt={request['run_attempt']} -->\n"
            "> push 调试路径结果：OLD 为该分支上一次 push，NEW 为本次 push；非 main 基线，"
            "不构成正式回归结论。\n\n")
    write_report(api, number, existing, body + render_summary(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    resolver = commands.add_parser("resolve")
    resolver.add_argument("--repository", required=True)
    resolver.add_argument("--output", required=True)
    preparer = commands.add_parser("prepare")
    preparer.add_argument("--repository", required=True)
    preparer.add_argument("--request", required=True)
    preparer.add_argument("--output", required=True)
    executor = commands.add_parser("execute")
    executor.add_argument("--repository", required=True)
    executor.add_argument("--staging", required=True)
    executor.add_argument("--results", required=True)
    executor.add_argument("--local-root", default="/workspace/model-op-perf")
    executor.add_argument("--shared-archives")
    reporter = commands.add_parser("report")
    reporter.add_argument("--repository", required=True)
    reporter.add_argument("--request", required=True)
    reporter.add_argument("--results", required=True)
    reporter.add_argument("--output", required=True)
    reporter.add_argument("--cluster-status", required=True)
    publisher = commands.add_parser("publish")
    publisher.add_argument("--repository", required=True)
    publisher.add_argument("--request", required=True)
    publisher.add_argument("--report", required=True)
    publisher.add_argument("--compare-result", required=True, choices=("success", "failure", "cancelled", "skipped"))
    binding = commands.add_parser("check-binding")
    binding.add_argument("--freeze-attempt", required=True)
    binding.add_argument("--artifact-id", required=True)
    verifier = commands.add_parser("verify-request")
    verifier.add_argument("--repository", required=True)
    verifier.add_argument("--request", required=True)
    args = parser.parse_args()
    try:
        {
            "resolve": resolve, "prepare": prepare, "execute": execute, "report": report, "publish": publish,
            "check-binding": check_binding, "verify-request": verify_request
        }[args.command](args)
    except (Rejected, OSError, ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, RecursionError,
            subprocess.TimeoutExpired) as exc:
        print("model-op-perf: " + (str(exc) if isinstance(exc, Rejected) else "control_failed"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
