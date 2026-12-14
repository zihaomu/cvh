#!/usr/bin/env python3
"""Produce and judge traceable Pipeline Normalize cross-revision evidence.

The product exposes one Normalize behavior at a time.  This tool compares two
clean binaries built from separate Git revisions; role names live only in the
benchmark evidence and never select a product execution mode.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, NamedTuple, Sequence, Tuple


ROLE_NAMES = ("baseline", "candidate")
EXPECTED_IMPLEMENTATIONS = {
    "cvh_staged",
    "cvh_fused_scalar",
    "cvh_fused_auto",
    "opencv_explicit",
}
SHA256_PREFIX = "sha256:"
ORCHESTRATION_CHAIN_ALGORITHM = "sha256-campaign-then-evidence-v1"
FORMAL_REGISTRY_TYPE = "cvh.pipeline-normalize.formal-experiment"
FORMAL_REGISTRY_SLOT_FIELDS = (
    "campaign_id",
    "device_id",
    "device_class",
    "physical_device_fingerprint",
    "device_class_fingerprint",
    "device_probe_sha256",
    "device_probe",
    "expected_output_path_token",
)
SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


class EvidenceError(RuntimeError):
    """A reproducibility, correctness, or evidence-contract failure."""


class ArtifactSnapshot(NamedTuple):
    """One immutable read of a bound campaign artifact."""

    path: Path
    data: bytes
    sha256: str


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(data: bytes) -> str:
    return SHA256_PREFIX + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return SHA256_PREFIX + digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def parse_json_snapshot(data: bytes, path: Path) -> dict:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceError(f"cannot parse JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise EvidenceError(f"JSON root must be an object: {path}")
    return value


def load_json_snapshot(path: Path) -> Tuple[dict, str]:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise EvidenceError(f"cannot read JSON {path}: {error}") from error
    value = parse_json_snapshot(data, path)
    return value, sha256_bytes(data)


def load_json(path: Path) -> dict:
    return load_json_snapshot(path)[0]


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Publish one complete file without ever replacing an existing artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise EvidenceError(f"refusing to overwrite artifact: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise EvidenceError(f"refusing to overwrite artifact: {path}") from error
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, json.dumps(value, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def atomic_write_text(path: Path, value: str) -> None:
    atomic_write_bytes(path, value.encode("utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def require_sha256(value: Any, label: str) -> str:
    require(
        isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None,
        f"{label} must be sha256 followed by 64 lowercase hex digits",
    )
    return value


def validate_decision(decision: Mapping[str, Any]) -> None:
    require(decision.get("schema_version") == 1, "decision schema_version must be 1")
    require(decision.get("status") == "frozen", "decision manifest must be frozen")
    require(
        decision.get("scope") == "pipeline_normalize_cross_revision",
        "unexpected decision scope",
    )
    benchmark = decision.get("benchmark")
    roles = decision.get("roles")
    gates = decision.get("gates")
    attempts = decision.get("attempt_policy")
    registry = decision.get("formal_experiment_registry")
    devices = decision.get("device_policy")
    source = decision.get("source_policy")
    external = decision.get("external_gates")
    require(isinstance(benchmark, dict), "missing benchmark policy")
    require(isinstance(roles, dict), "missing role policy")
    require(isinstance(gates, dict), "missing gate policy")
    require(isinstance(attempts, dict), "missing attempt policy")
    require(isinstance(registry, dict), "missing formal experiment registry policy")
    require(isinstance(devices, dict), "missing device policy")
    require(isinstance(source, dict), "missing source policy")
    require(isinstance(external, dict), "missing external gate policy")
    require(set(roles) == set(ROLE_NAMES), "decision roles must be baseline/candidate")
    require(
        roles
        == {
            "baseline": {
                "numeric_contract": "pipeline-normalize-exact-divide",
                "recipe_contract_version": 1,
            },
            "candidate": {
                "numeric_contract": "pipeline-normalize-prepared-reciprocal",
                "recipe_contract_version": 2,
            },
        },
        "numeric role contracts changed",
    )

    case_ids = benchmark.get("case_ids")
    cache_modes = benchmark.get("cache_modes")
    sessions = benchmark.get("sessions")
    order = benchmark.get("process_order")
    require(case_ids == [f"PF{index}" for index in range(1, 7)], "cases must be PF1-PF6")
    require(cache_modes == ["hot", "streaming"], "cache modes must be hot/streaming")
    require(benchmark.get("target") == "cvh_benchmark_pipeline_compare", "benchmark target changed")
    require(benchmark.get("implementation") == "cvh_fused_auto", "benchmark implementation changed")
    require(sessions == 7 and benchmark.get("minimum_sessions") == 5, "session policy changed")
    require(isinstance(order, list) and len(order) == sessions, "process order/session mismatch")
    expected_order = [
        "baseline,candidate" if index % 2 == 0 else "candidate,baseline"
        for index in range(sessions)
    ]
    require(order == expected_order, "process order must be balanced alternating AB/BA")
    require(benchmark.get("profile") == "stable", "formal profile must be stable")
    require(benchmark.get("threads") == 1, "formal benchmark must be single-threaded")
    require(benchmark.get("ring_mib") == 64, "streaming ring must stay 64 MiB")
    require(benchmark.get("warmup") == 20, "formal warmup must stay 20")
    require(benchmark.get("iters") == 50, "formal iters must stay 50")
    require(benchmark.get("repeats") == 15, "formal repeats must stay 15")
    require(
        benchmark.get("csv_schema_version") == 4,
        "cross-revision producer requires Pipeline CSV schema v4",
    )

    require(attempts.get("maximum_retries") == 0, "formal retries must remain disabled")
    require(
        attempts.get("maximum_attempts") == sessions,
        "maximum attempts must equal frozen session count",
    )
    require(attempts.get("preserve_all_attempts") is True, "raw attempts must be preserved")
    require(attempts.get("failure_action") == "stop_campaign", "failures must stop campaign")
    require(
        attempts.get("forbid_replacement_for")
        == [
            "cv_failure",
            "performance_failure",
            "correctness_failure",
            "identity_failure",
        ],
        "attempt replacement policy changed",
    )
    require(registry.get("schema_version") == 1, "formal registry policy schema must be 1")
    require(registry.get("required") is True, "formal experiment registry must remain required")
    require(registry.get("exact_slots") == 2, "formal experiment registry must have two slots")
    require(
        registry.get("require_pre_measurement_publication") is True,
        "formal registry must be published before measurement",
    )
    require(registry.get("require_source_pair") is True, "formal registry must bind source pair")
    require(
        registry.get("required_slot_fields") == list(FORMAL_REGISTRY_SLOT_FIELDS),
        "formal registry slot fields changed",
    )

    positive = gates.get("positive_cases")
    negative = gates.get("negative_control_cases")
    require(positive == ["PF1", "PF2", "PF4", "PF5", "PF6"], "positive cases changed")
    require(negative == ["PF3"], "negative-control cases changed")
    require(gates.get("bootstrap_samples") == 10000, "bootstrap samples changed")
    require(gates.get("bootstrap_seed") == 20260822, "bootstrap seed changed")
    require(
        gates.get("bootstrap_statistic")
        == "geometric_mean_of_paired_session_p50_ratios",
        "paired bootstrap statistic changed",
    )
    require(math.isclose(float(gates.get("cv_max", -1)), 0.03), "CV gate must stay 3%")
    require(
        math.isclose(float(gates.get("benefit_median_speedup_min", -1)), 1.10),
        "benefit median gate must stay 1.10x",
    )
    require(
        math.isclose(float(gates.get("benefit_ci95_low_min", -1)), 1.05),
        "benefit CI gate must stay 1.05x",
    )
    require(
        math.isclose(float(gates.get("retention_speedup_min", -1)), 0.98),
        "retention gate must stay 0.98x",
    )
    require(
        math.isclose(float(gates.get("candidate_p95_speedup_min", -1)), 0.98),
        "p95 gate must stay 0.98x",
    )
    require(gates.get("p95_statistic") == "median_of_paired_session_ratios", "p95 statistic changed")
    for field in (
        "require_role_checksum_stability",
        "require_cross_role_checksum_difference",
        "require_recipe_fingerprint_difference",
    ):
        require(gates.get(field) is True, f"numeric gate disabled: {field}")
    require(devices.get("formal_target_os") == "linux", "formal target OS changed")
    require(devices.get("formal_target_arches") == ["aarch64", "arm64"], "formal target architectures changed")
    require(devices.get("minimum_distinct_devices") == 2, "two devices required")
    require(devices.get("minimum_distinct_device_classes") == 2, "two device classes required")
    require(devices.get("each_device_must_pass") is True, "each device must pass")
    require(devices.get("cross_device_averaging") is False, "cross-device averaging forbidden")
    require(devices.get("require_physical_device_fingerprint") is True, "physical device fingerprint gate required")
    require(devices.get("require_device_class_fingerprint") is True, "device class fingerprint gate required")
    require(devices.get("apple_macos_evidence") == "diagnostic_only", "Apple evidence policy changed")
    require(devices.get("record_governor") is True, "governor recording disabled")
    require(devices.get("record_affinity") is True, "affinity recording disabled")
    require(source.get("require_clean_git_revisions") is True, "clean revisions required")
    require(source.get("require_full_commit_ids") is True, "full commit ids required")
    require(source.get("require_distinct_commits") is True, "distinct commits required")
    require(source.get("require_identical_harness") is True, "identical harness required")
    require(source.get("require_baseline_ancestor") is True, "baseline ancestry required")
    require(source.get("require_candidate_diff_binding") is True, "candidate diff binding required")
    require(source.get("require_release_build") is True, "Release build required")
    require(source.get("require_distinct_build_directories") is True, "distinct build directories required")
    require(source.get("build_parallelism") == 2, "build parallelism changed")
    require(source.get("candidate_product_prefix") == "include/cvh/", "candidate product prefix changed")
    require(
        source.get("candidate_product_changed_paths")
        == [
            "include/cvh/pipeline/detail/ir.hpp",
            "include/cvh/pipeline/detail/neon_model_input_fused.hpp",
            "include/cvh/pipeline/detail/normalize_arithmetic.hpp",
            "include/cvh/pipeline/detail/planner.hpp",
            "include/cvh/pipeline/detail/scalar_model_input_fused.hpp",
            "include/cvh/pipeline/detail/scalar_quantized_model_input_fused.hpp",
            "include/cvh/pipeline/detail/scalar_stage_executor.hpp",
            "include/cvh/pipeline/detail/scalar_yuv_model_input_fused.hpp",
            "include/cvh/pipeline/detail/scalar_yuv_quantized_model_input_fused.hpp",
            "include/cvh/pipeline/pipeline.h",
            "include/cvh/recipes/model_input.h",
        ],
        "candidate product allowlist changed",
    )
    require(
        source.get("candidate_non_product_prefixes")
        == ["benchmark/results/", "doc/", "test/"],
        "candidate non-product prefixes changed",
    )
    require(
        source.get("candidate_non_product_paths") == ["benchmark/readme.md"],
        "candidate non-product paths changed",
    )
    assembly = external.get("candidate_assembly")
    quality = external.get("model_quality")
    opencv = external.get("opencv_equivalent_baseline")
    require(isinstance(assembly, dict) and assembly.get("required") is True, "assembly gate must remain required")
    require(
        assembly.get("pass_validation_state")
        == "blocked_until_n3_independent_auditor",
        "assembly pass must remain blocked until the maintained auditor exists",
    )
    required_scopes = assembly.get("required_scopes")
    require(
        required_scopes
        == [
            "scalar-stage-u8",
            "scalar-stage-f32",
            "packed-f32-scalar",
            "packed-quantized-scalar",
            "yuv420-f32-scalar",
            "yuv420-quantized-scalar",
            "neon-nearest-vector",
            "neon-linear-exact2-nchw-vector",
            "neon-linear-exact2-nhwc-vector",
            "neon-linear-exact3-vector",
            "neon-scalar-tail",
            "neon-letterbox-padding",
        ],
        "assembly scope policy changed",
    )
    for field in (
        "normalize_hot_path_fdiv",
        "normalize_hot_path_frecpe",
        "normalize_hot_path_frecps",
    ):
        require(assembly.get(field) == 0, f"assembly {field} gate must stay zero")
    require(isinstance(quality, dict) and quality.get("required") is True, "model-quality gate must remain required")
    require(
        quality.get("pass_validation_state")
        == "blocked_until_prefrozen_evaluator",
        "model-quality pass must remain blocked until inputs/evaluator are prefrozen",
    )
    require(quality.get("policy") == "frozen_model_task_thresholds", "model-quality policy changed")
    require(isinstance(opencv, dict) and opencv.get("required_for_public_pipeline_claim") is True, "OpenCV gate must remain required")
    require(
        opencv.get("pass_validation_state") == "raw_samples_recomputed",
        "OpenCV pass must be derived from raw samples",
    )
    require(int(opencv.get("minimum_sessions", 0)) >= 3, "OpenCV gate needs three sessions")
    require(math.isclose(float(opencv.get("cv_max", -1)), 0.03), "OpenCV CV gate must stay 3%")
    require(math.isclose(float(opencv.get("family_geomean_speedup_min", -1)), 1.20), "OpenCV family gate must stay 1.20x")
    require(math.isclose(float(opencv.get("main_case_non_regression_min", -1)), 0.95), "OpenCV non-regression gate must stay 0.95x")
    require(opencv.get("required_cache_modes") == ["hot", "streaming"], "OpenCV cache modes changed")
    harness_files = decision.get("harness_files")
    require(isinstance(harness_files, list) and harness_files, "harness_files must be non-empty")
    require(len(harness_files) == len(set(harness_files)), "duplicate harness file")
    required_harness_files = {
        "CMakeLists.txt",
        "benchmark/common/benchmark_common.h",
        "benchmark/common/benchmark_csv.h",
        "benchmark/common/benchmark_metadata.h",
        "benchmark/pipeline_compare_backend.h",
        "benchmark/pipeline_compare_header_benchmark.cpp",
        "benchmark/pipeline_compare_opencv_backend.cpp",
        "benchmark/pipeline_model_input_cases.csv",
        "benchmark/pipeline_normalize_cross_revision_decision.json",
        "scripts/pipeline_normalize_cross_revision.py",
        "scripts/report_pipeline_proof.py",
    }
    require(
        set(harness_files) == required_harness_files,
        "decision harness file set changed",
    )


def require_registry_token(value: Any, label: str) -> str:
    require(
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value) is not None,
        f"{label} must be a portable 1-128 character path token",
    )
    return value


def formal_output_path_token(path: Path) -> str:
    return sha256_bytes(
        b"cvh-formal-output-path-v1\0" + str(path.resolve()).encode("utf-8")
    )


def validate_formal_registry_document(
    registry: Mapping[str, Any],
    decision: Mapping[str, Any],
    decision_sha256: str,
) -> Dict[str, dict]:
    policy = decision["formal_experiment_registry"]
    require(registry.get("schema_version") == policy["schema_version"], "registry schema mismatch")
    require(registry.get("registry_type") == FORMAL_REGISTRY_TYPE, "registry type mismatch")
    require(registry.get("status") == "frozen", "formal registry must be frozen")
    require(
        registry.get("publication_requirement")
        == "publish-registry-sha256-before-first-campaign",
        "formal registry publication requirement missing",
    )
    require_registry_token(registry.get("experiment_id"), "registry experiment_id")
    decision_binding = registry.get("decision")
    require(isinstance(decision_binding, dict), "registry decision binding missing")
    require(
        decision_binding.get("decision_id") == decision["decision_id"],
        "registry decision id mismatch",
    )
    require(
        decision_binding.get("sha256") == decision_sha256,
        "registry decision hash mismatch",
    )
    source_pair = registry.get("source_pair")
    validate_source_pair_document(decision, source_pair)
    slots = registry.get("slots")
    require(isinstance(slots, list), "registry slots missing")
    require(len(slots) == int(policy["exact_slots"]), "registry must contain exactly two slots")
    slots_by_campaign: Dict[str, dict] = {}
    unique_fields: Dict[str, set[str]] = {
        field: set()
        for field in (
            "campaign_id",
            "device_id",
            "device_class",
            "physical_device_fingerprint",
            "device_class_fingerprint",
            "device_probe_sha256",
            "expected_output_path_token",
        )
    }
    for index, slot in enumerate(slots, start=1):
        require(isinstance(slot, dict), f"registry slot {index} must be an object")
        require(
            all(field in slot for field in FORMAL_REGISTRY_SLOT_FIELDS),
            f"registry slot {index} omits required fields",
        )
        campaign_id = require_registry_token(slot.get("campaign_id"), f"registry slot {index} campaign_id")
        for field in ("device_id", "device_class"):
            value = slot.get(field)
            require(
                isinstance(value, str) and bool(value.strip()) and len(value) <= 256,
                f"registry slot {index} {field} is invalid",
            )
        require_sha256(
            slot.get("physical_device_fingerprint"),
            f"registry slot {index} physical device fingerprint",
        )
        require_sha256(
            slot.get("device_class_fingerprint"),
            f"registry slot {index} device class fingerprint",
        )
        require_sha256(
            slot.get("device_probe_sha256"),
            f"registry slot {index} device probe sha256",
        )
        probe = slot.get("device_probe")
        require(isinstance(probe, dict), f"registry slot {index} embedded probe missing")
        require(
            probe.get("schema_version") == 1
            and probe.get("probe_type") == "cvh.pipeline-normalize.device",
            f"registry slot {index} embedded probe identity mismatch",
        )
        require(
            sha256_bytes(json.dumps(probe, indent=2, sort_keys=True).encode("utf-8") + b"\n")
            == slot["device_probe_sha256"],
            f"registry slot {index} embedded probe hash mismatch",
        )
        embedded_device = probe.get("device")
        require(isinstance(embedded_device, dict), f"registry slot {index} probe device missing")
        for field in (
            "device_id",
            "device_class",
            "physical_device_fingerprint",
            "device_class_fingerprint",
        ):
            require(
                embedded_device.get(field) == slot.get(field),
                f"registry slot {index} embedded probe {field} mismatch",
            )
        require_sha256(
            slot.get("expected_output_path_token"),
            f"registry slot {index} expected output path token",
        )
        for field, observed in unique_fields.items():
            value = str(slot[field])
            require(value not in observed, f"registry has duplicate {field}: {value}")
            observed.add(value)
        slots_by_campaign[campaign_id] = dict(slot)
    return slots_by_campaign


def load_formal_experiment_registry(
    registry_path: Path,
    decision: Mapping[str, Any],
    decision_path: Path,
) -> dict:
    registry_path = registry_path.resolve()
    require(registry_path.is_file(), f"formal experiment registry missing: {registry_path}")
    registry, registry_sha256 = load_json_snapshot(registry_path)
    slots = validate_formal_registry_document(
        registry,
        decision,
        sha256_file(decision_path.resolve()),
    )
    return {
        "path": str(registry_path),
        "sha256": registry_sha256,
        "document": registry,
        "slots": slots,
    }


def run_checked(command: Sequence[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        list(command),
        cwd=str(cwd) if cwd is not None else None,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise EvidenceError(
            f"command failed ({completed.returncode}): {shlex.join(command)}\n"
            f"{completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def git_output(root: Path, *arguments: str) -> str:
    return run_checked(("git", "-C", str(root), *arguments))


def git_identity(root: Path) -> dict:
    root = root.resolve()
    require((root / ".git").exists(), f"not a Git worktree: {root}")
    commit = git_output(root, "rev-parse", "HEAD")
    require(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "full commit required")
    dirty_lines = git_output(root, "status", "--porcelain", "--untracked-files=all")
    staged_listing = subprocess.run(
        ("git", "-C", str(root), "ls-files", "-s", "-z"),
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    return {
        "root": str(root),
        "commit": commit,
        "dirty": bool(dirty_lines),
        "dirty_entries": dirty_lines.splitlines(),
        "source_state": sha256_bytes(staged_listing),
        "source_state_algorithm": "sha256(git-ls-files-stage-z-v1)",
    }


def git_bytes(root: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        ("git", "-C", str(root), *arguments),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        raise EvidenceError(
            f"git command failed ({completed.returncode}): "
            f"git -C {root} {shlex.join(arguments)}\n"
            f"{completed.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return completed.stdout


def validate_candidate_changed_paths(
    decision: Mapping[str, Any], changed_paths: Sequence[str]
) -> None:
    policy = decision["source_policy"]
    product_prefix = policy["candidate_product_prefix"]
    product_allowlist = set(policy["candidate_product_changed_paths"])
    non_product_prefixes = tuple(policy["candidate_non_product_prefixes"])
    non_product_paths = set(policy["candidate_non_product_paths"])
    require(bool(changed_paths), "candidate revision has no changed paths")
    require(
        list(changed_paths) == sorted(set(changed_paths)),
        "candidate changed paths must be unique and sorted",
    )
    saw_product_change = False
    for path in changed_paths:
        require(
            isinstance(path, str)
            and path
            and not path.startswith("/")
            and ".." not in Path(path).parts,
            f"invalid candidate changed path: {path!r}",
        )
        if path.startswith(product_prefix):
            require(path in product_allowlist, f"candidate product path is outside Normalize scope: {path}")
            saw_product_change = True
        else:
            require(
                path in non_product_paths
                or any(path.startswith(prefix) for prefix in non_product_prefixes),
                f"candidate changed path is outside frozen scope: {path}",
            )
    require(saw_product_change, "candidate diff contains no Normalize product change")


def source_pair_identity(
    decision: Mapping[str, Any], baseline_root: Path, candidate_root: Path
) -> dict:
    baseline = git_identity(baseline_root)
    candidate = git_identity(candidate_root)
    require(not baseline["dirty"] and not candidate["dirty"], "source-pair revisions must be clean")
    require(baseline["commit"] != candidate["commit"], "source-pair commits must differ")
    git_bytes(candidate_root, "cat-file", "-e", f"{baseline['commit']}^{{commit}}")
    git_bytes(
        candidate_root,
        "merge-base",
        "--is-ancestor",
        baseline["commit"],
        candidate["commit"],
    )
    changed_bytes = git_bytes(
        candidate_root,
        "diff",
        "--name-only",
        "--diff-filter=ACDMRTUXB",
        "-z",
        baseline["commit"],
        candidate["commit"],
        "--",
    )
    changed_paths = sorted(
        part.decode("utf-8") for part in changed_bytes.split(b"\0") if part
    )
    validate_candidate_changed_paths(decision, changed_paths)
    diff_bytes = git_bytes(
        candidate_root,
        "diff",
        "--binary",
        "--full-index",
        baseline["commit"],
        candidate["commit"],
        "--",
    )
    return {
        "baseline_commit": baseline["commit"],
        "candidate_commit": candidate["commit"],
        "baseline_source_state": baseline["source_state"],
        "candidate_source_state": candidate["source_state"],
        "candidate_diff_sha256": sha256_bytes(diff_bytes),
        "candidate_diff_patch": diff_bytes.decode("utf-8"),
        "candidate_changed_paths": changed_paths,
        "lineage": "baseline-is-ancestor-of-candidate",
    }


def validate_source_pair_document(
    decision: Mapping[str, Any], source_pair: Mapping[str, Any]
) -> None:
    require(
        isinstance(source_pair, dict)
        and source_pair.get("lineage") == "baseline-is-ancestor-of-candidate",
        "formal registry source-pair lineage missing",
    )
    for field in ("baseline_commit", "candidate_commit"):
        value = source_pair.get(field)
        require(
            isinstance(value, str)
            and re.fullmatch(r"[0-9a-f]{40}", value) is not None,
            f"source-pair {field} must be a full commit",
        )
    require(
        source_pair["baseline_commit"] != source_pair["candidate_commit"],
        "source-pair commits must differ",
    )
    for field in (
        "baseline_source_state",
        "candidate_source_state",
        "candidate_diff_sha256",
    ):
        require_sha256(source_pair.get(field), f"source-pair {field}")
    patch = source_pair.get("candidate_diff_patch")
    require(isinstance(patch, str) and patch, "source-pair candidate diff patch missing")
    require(
        sha256_bytes(patch.encode("utf-8")) == source_pair["candidate_diff_sha256"],
        "source-pair candidate diff hash mismatch",
    )
    changed_paths = source_pair.get("candidate_changed_paths")
    require(isinstance(changed_paths, list), "source-pair changed paths missing")
    validate_candidate_changed_paths(decision, changed_paths)


def harness_identity(root: Path, relative_paths: Sequence[str]) -> dict:
    digest = hashlib.sha256()
    files: Dict[str, str] = {}
    for relative in relative_paths:
        path = root / relative
        require(path.is_file(), f"harness file missing from {root}: {relative}")
        contents = path.read_bytes()
        current = sha256_bytes(contents)
        files[relative] = current
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(contents)
        digest.update(b"\0")
    return {
        "digest": SHA256_PREFIX + digest.hexdigest(),
        "algorithm": "sha256(relative-path-nul-content-nul-v1)",
        "files": files,
    }


def read_cmake_cache(build_dir: Path) -> dict:
    cache_path = build_dir / "CMakeCache.txt"
    require(cache_path.is_file(), f"missing CMakeCache.txt: {cache_path}")
    values: Dict[str, str] = {}
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line or ":" not in line:
            continue
        key_and_type, value = line.split("=", 1)
        key, _ = key_and_type.split(":", 1)
        values[key] = value
    selected_keys = (
        "CMAKE_BUILD_TYPE",
        "CMAKE_HOME_DIRECTORY",
        "CMAKE_CXX_COMPILER",
        "CMAKE_CXX_COMPILER_ID",
        "CMAKE_CXX_COMPILER_VERSION",
        "CMAKE_CXX_COMPILER_TARGET",
        "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE",
        "CMAKE_EXE_LINKER_FLAGS",
        "CMAKE_EXE_LINKER_FLAGS_RELEASE",
        "CMAKE_INTERPROCEDURAL_OPTIMIZATION",
        "CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE",
        "CMAKE_LINKER",
        "CMAKE_AR",
        "CMAKE_RANLIB",
        "CMAKE_SYSROOT",
        "CMAKE_TOOLCHAIN_FILE",
        "CMAKE_GENERATOR",
        "CMAKE_MAKE_PROGRAM",
        "CMAKE_OSX_ARCHITECTURES",
        "CMAKE_OSX_DEPLOYMENT_TARGET",
        "CMAKE_OSX_SYSROOT",
        "CMAKE_SYSTEM_NAME",
        "CMAKE_SYSTEM_PROCESSOR",
        "CVH_BUILD_BENCHMARKS",
        "CVH_ENABLE_OPENCV_COMPARE",
        "CVH_ENABLE_OPTIMIZATION",
        "OpenCV_DIR",
    )
    return {
        "path": str(cache_path.resolve()),
        "sha256": sha256_file(cache_path),
        "values": {key: values.get(key, "not_set") for key in selected_keys},
    }


def cpu_model() -> str:
    if platform.system().lower() == "darwin":
        try:
            return run_checked(("sysctl", "-n", "machdep.cpu.brand_string"))
        except EvidenceError:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        parsed: Dict[str, List[str]] = {}
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if value:
                parsed.setdefault(key.strip().lower(), []).append(value)
        for key in ("model name", "hardware", "cpu model", "model"):
            values = parsed.get(key, [])
            if values:
                return values[0]
    return platform.processor() or "unknown"


def read_identity_material(paths: Sequence[Path]) -> Tuple[List[str], List[bytes]]:
    sources: List[str] = []
    values: List[bytes] = []
    for path in paths:
        try:
            value = path.read_bytes().strip().rstrip(b"\0")
        except OSError:
            continue
        if value:
            sources.append(str(path))
            values.append(value)
    return sources, values


def host_identity(device_id: str, device_class: str) -> dict:
    governors: List[str] = []
    for path in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")):
        try:
            governors.append(path.read_text(encoding="utf-8").strip())
        except OSError:
            governors.append("unreadable")
    if hasattr(os, "sched_getaffinity"):
        affinity = ",".join(str(value) for value in sorted(os.sched_getaffinity(0)))
    else:
        affinity = "not_supported"
    hardware_sources, hardware_values = read_identity_material(
        (
            Path("/sys/class/dmi/id/product_uuid"),
            Path("/sys/class/dmi/id/product_serial"),
            Path("/sys/class/dmi/id/board_serial"),
            Path("/sys/firmware/devicetree/base/serial-number"),
            Path("/proc/device-tree/serial-number"),
            Path("/sys/devices/soc0/serial_number"),
        )
    )
    machine_sources, machine_values = read_identity_material(
        (Path("/etc/machine-id"),)
    )
    if not hardware_values and platform.system().lower() == "darwin":
        try:
            ioreg = run_checked(("ioreg", "-rd1", "-c", "IOPlatformExpertDevice"))
            match = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', ioreg)
            if match:
                hardware_sources.append("ioreg:IOPlatformUUID")
                hardware_values.append(match.group(1).encode("utf-8"))
        except EvidenceError:
            pass
    board_sources, board_values = read_identity_material(
        (
            Path("/sys/firmware/devicetree/base/model"),
            Path("/proc/device-tree/model"),
            Path("/sys/class/dmi/id/product_name"),
            Path("/sys/class/dmi/id/board_name"),
            Path("/sys/class/dmi/id/sys_vendor"),
        )
    )
    model = cpu_model()
    class_components = {
        "target_arch": platform.machine().lower(),
        "cpu_model": model,
        "board_identity_sha256": sha256_bytes(b"\0".join(board_values))
        if board_values
        else "not_available",
    }
    class_digest = sha256_bytes(canonical_json_bytes(class_components))
    physical_digest = (
        sha256_bytes(
            b"cvh-hardware-identity-v1\0"
            + b"\0".join(sorted(set(hardware_values)))
        )
        if hardware_values
        else "not_available"
    )
    return {
        "device_id": device_id,
        "device_class": device_class,
        "cpu_model": model,
        "target_os": platform.system().lower(),
        "target_arch": platform.machine().lower(),
        "os_release": platform.release(),
        "governors": sorted(set(governors)) if governors else ["not_available"],
        "affinity": affinity,
        "physical_device_fingerprint": physical_digest,
        "device_class_fingerprint": class_digest,
        "hardware_identity_sources": hardware_sources,
        "machine_identity_sources": machine_sources,
        "machine_identity_sha256": sha256_bytes(b"\0".join(machine_values))
        if machine_values
        else "not_available",
        "logical_cpu_count": os.cpu_count() or 0,
        "device_class_identity_sources": board_sources,
        "device_class_components": class_components,
    }


def opencv_identity(source_dir: Path | None, cache: Mapping[str, Any]) -> dict:
    if source_dir is None:
        return {
            "source": "not_provided",
            "commit": "not_provided",
            "dirty": "not_provided",
            "source_state": "not_provided",
            "build_dir": cache["values"].get("OpenCV_DIR", "not_set"),
            "build_state": "not_provided",
        }
    source = git_identity(source_dir)
    opencv_dir = Path(cache["values"].get("OpenCV_DIR", ""))
    build_root = opencv_dir
    for candidate in (opencv_dir, *opencv_dir.parents):
        if (candidate / "CMakeCache.txt").is_file():
            build_root = candidate
            break
    paths: List[Path] = []
    if (build_root / "CMakeCache.txt").is_file():
        paths.append(build_root / "CMakeCache.txt")
    for pattern in ("**/libopencv_core.*", "**/libopencv_imgproc.*"):
        paths.extend(sorted(path for path in build_root.glob(pattern) if path.is_file()))
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        relative = str(path.relative_to(build_root))
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "source": source["root"],
        "commit": source["commit"],
        "dirty": source["dirty"],
        "source_state": source["source_state"],
        "build_dir": str(build_root.resolve()),
        "build_state": SHA256_PREFIX + digest.hexdigest() if paths else "not_provided",
    }


def role_identity(
    source_dir: Path,
    build_dir: Path,
    target: str,
    harness_files: Sequence[str],
) -> dict:
    source = git_identity(source_dir)
    cache = read_cmake_cache(build_dir.resolve())
    configured_source = Path(cache["values"]["CMAKE_HOME_DIRECTORY"]).resolve()
    require(
        configured_source == source_dir.resolve(),
        f"build directory is configured for another source tree: "
        f"{configured_source} != {source_dir.resolve()}",
    )
    compiler = Path(cache["values"]["CMAKE_CXX_COMPILER"])
    require(compiler.is_file(), f"configured C++ compiler missing: {compiler}")
    compiler_sha256 = sha256_file(compiler.resolve())
    toolchain_value = cache["values"].get("CMAKE_TOOLCHAIN_FILE", "not_set")
    if toolchain_value not in {"", "not_set"}:
        toolchain_path = Path(toolchain_value).resolve()
        require(toolchain_path.is_file(), f"configured toolchain file missing: {toolchain_path}")
        toolchain_sha256 = sha256_file(toolchain_path)
    else:
        toolchain_sha256 = "not_set"
    binary = (build_dir / target).resolve()
    if platform.system().lower() == "windows" and not binary.is_file():
        binary = binary.with_suffix(".exe")
    require(binary.is_file(), f"benchmark binary missing: {binary}")
    return {
        "source": source,
        "build_dir": str(build_dir.resolve()),
        "build_cache": cache,
        "compiler_sha256": compiler_sha256,
        "toolchain_sha256": toolchain_sha256,
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "harness": harness_identity(source_dir.resolve(), harness_files),
    }


def validate_role_identities(
    decision: Mapping[str, Any],
    identities: Mapping[str, Mapping[str, Any]],
    diagnostic: bool,
) -> None:
    source_policy = decision["source_policy"]
    baseline = identities["baseline"]
    candidate = identities["candidate"]
    if source_policy["require_distinct_build_directories"]:
        require(
            baseline["build_dir"] != candidate["build_dir"],
            "baseline and candidate must use distinct build directories",
        )
    if source_policy["require_distinct_commits"]:
        require(
            baseline["source"]["commit"] != candidate["source"]["commit"],
            "baseline and candidate commits must differ",
        )
    if source_policy["require_identical_harness"]:
        require(
            baseline["harness"]["digest"] == candidate["harness"]["digest"],
            "baseline and candidate harness digests differ",
        )
    if source_policy["require_clean_git_revisions"] and not diagnostic:
        for role in ROLE_NAMES:
            require(
                identities[role]["source"]["dirty"] is False,
                f"formal {role} source revision is dirty",
            )

    comparable_cache_keys = (
        "CMAKE_BUILD_TYPE",
        "CMAKE_CXX_COMPILER",
        "CMAKE_CXX_COMPILER_ID",
        "CMAKE_CXX_COMPILER_VERSION",
        "CMAKE_CXX_COMPILER_TARGET",
        "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE",
        "CMAKE_EXE_LINKER_FLAGS",
        "CMAKE_EXE_LINKER_FLAGS_RELEASE",
        "CMAKE_INTERPROCEDURAL_OPTIMIZATION",
        "CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE",
        "CMAKE_LINKER",
        "CMAKE_AR",
        "CMAKE_RANLIB",
        "CMAKE_SYSROOT",
        "CMAKE_TOOLCHAIN_FILE",
        "CMAKE_GENERATOR",
        "CMAKE_MAKE_PROGRAM",
        "CMAKE_OSX_ARCHITECTURES",
        "CMAKE_OSX_DEPLOYMENT_TARGET",
        "CMAKE_OSX_SYSROOT",
        "CMAKE_SYSTEM_NAME",
        "CMAKE_SYSTEM_PROCESSOR",
        "CVH_BUILD_BENCHMARKS",
        "CVH_ENABLE_OPENCV_COMPARE",
        "CVH_ENABLE_OPTIMIZATION",
        "OpenCV_DIR",
    )
    for key in comparable_cache_keys:
        baseline_value = baseline["build_cache"]["values"].get(key)
        candidate_value = candidate["build_cache"]["values"].get(key)
        require(
            baseline_value == candidate_value,
            f"baseline/candidate CMake mismatch for {key}: "
            f"{baseline_value!r} != {candidate_value!r}",
        )
    require(
        baseline["compiler_sha256"] == candidate["compiler_sha256"],
        "baseline/candidate compiler binary mismatch",
    )
    require(
        baseline["toolchain_sha256"] == candidate["toolchain_sha256"],
        "baseline/candidate toolchain file mismatch",
    )
    for role in ROLE_NAMES:
        values = identities[role]["build_cache"]["values"]
        require(values["CMAKE_BUILD_TYPE"].lower() == "release", f"{role} is not Release")
        require(values["CVH_BUILD_BENCHMARKS"].upper() == "ON", f"{role} benchmarks disabled")
        require(values["CVH_ENABLE_OPENCV_COMPARE"].upper() == "ON", f"{role} compare disabled")
        require(values["CVH_ENABLE_OPTIMIZATION"].upper() == "ON", f"{role} optimization disabled")


def build_target(build_dir: Path, target: str, parallelism: int) -> None:
    run_checked(
        (
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            target,
            "--parallel",
            str(parallelism),
        )
    )


def create_campaign(args: argparse.Namespace, decision: Mapping[str, Any]) -> Tuple[dict, Path]:
    decision_path = args.decision.resolve()
    output_dir = args.output_dir.resolve()
    formal_registry: dict | None = None
    registered_slot: dict | None = None
    if args.diagnostic:
        require(
            args.registry is None and args.registry_slot is None,
            "diagnostic campaigns cannot consume formal registry slots",
        )
    else:
        require(args.registry is not None, "formal campaign requires --registry")
        require(args.registry_slot is not None, "formal campaign requires --registry-slot")
        formal_registry = load_formal_experiment_registry(
            args.registry,
            decision,
            decision_path,
        )
        registered_slot = formal_registry["slots"].get(args.registry_slot)
        require(registered_slot is not None, "registry slot is not a registered campaign_id")
        require(args.campaign_id == args.registry_slot, "campaign id must equal registry slot")
        require(args.device_id == registered_slot["device_id"], "device id differs from registry slot")
        require(
            args.device_class == registered_slot["device_class"],
            "device class differs from registry slot",
        )
        require(
            formal_output_path_token(output_dir)
            == registered_slot["expected_output_path_token"],
            "formal output path differs from registry slot",
        )

    target = decision["benchmark"]["target"]
    if args.no_build and not args.diagnostic:
        raise EvidenceError(
            "formal campaign must rebuild the frozen target; --no-build is diagnostic only"
        )
    if not args.no_build:
        for build_dir in (args.baseline_build, args.candidate_build):
            build_target(
                build_dir.resolve(),
                target,
                int(decision["source_policy"]["build_parallelism"]),
            )
    identities = {
        "baseline": role_identity(
            args.baseline_source.resolve(),
            args.baseline_build.resolve(),
            target,
            decision["harness_files"],
        ),
        "candidate": role_identity(
            args.candidate_source.resolve(),
            args.candidate_build.resolve(),
            target,
            decision["harness_files"],
        ),
    }
    validate_role_identities(decision, identities, args.diagnostic)
    source_pair = None
    if not args.diagnostic:
        source_pair = source_pair_identity(
            decision,
            args.baseline_source.resolve(),
            args.candidate_source.resolve(),
        )
        require(
            source_pair == formal_registry["document"].get("source_pair"),
            "formal source pair differs from the prepublished registry",
        )
    host = host_identity(args.device_id, args.device_class)
    device_policy = decision["device_policy"]
    formal_host = (
        host["target_os"] == device_policy["formal_target_os"]
        and host["target_arch"] in device_policy["formal_target_arches"]
    )
    if not args.diagnostic:
        require(formal_host, "formal campaign requires an ARM64 Linux host")
        require(args.opencv_source is not None, "formal campaign requires --opencv-source")
        require_sha256(
            host["physical_device_fingerprint"],
            "formal physical device fingerprint",
        )
        require_sha256(
            host["device_class_fingerprint"],
            "formal device class fingerprint",
        )
        require(
            bool(host["hardware_identity_sources"]),
            "formal device has no hardware-bound identity source",
        )
        require(
            host["physical_device_fingerprint"]
            == registered_slot["physical_device_fingerprint"],
            "physical device fingerprint differs from registry slot",
        )
        require(
            host["device_class_fingerprint"]
            == registered_slot["device_class_fingerprint"],
            "device class fingerprint differs from registry slot",
        )
    opencv = opencv_identity(
        args.opencv_source.resolve() if args.opencv_source is not None else None,
        identities["baseline"]["build_cache"],
    )
    if not args.diagnostic and args.opencv_source is not None:
        require(opencv["dirty"] is False, "formal OpenCV source revision is dirty")
        require(opencv["build_state"] != "not_provided", "formal OpenCV build state missing")

    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise EvidenceError(f"refusing to reuse campaign directory: {output_dir}") from error
    decision_digest = sha256_file(decision_path)
    campaign = {
        "schema_version": 1,
        "campaign_id": args.campaign_id,
        "created_utc": utc_now(),
        "evidence_class": "diagnostic" if args.diagnostic else "formal_device",
        "producer_mode": "orchestrated",
        "chain_algorithm": ORCHESTRATION_CHAIN_ALGORITHM,
        "decision": {
            "path": str(decision_path),
            "sha256": decision_digest,
            "decision_id": decision["decision_id"],
        },
        "device": host,
        "roles": identities,
        "source_pair": source_pair if source_pair is not None else "diagnostic_not_bound",
        "opencv": opencv,
        "benchmark": decision["benchmark"],
        "process_order": decision["benchmark"]["process_order"],
        "attempt_policy": decision["attempt_policy"],
    }
    if formal_registry is not None and registered_slot is not None:
        campaign["formal_experiment"] = {
            "registry_type": FORMAL_REGISTRY_TYPE,
            "registry_schema_version": formal_registry["document"]["schema_version"],
            "experiment_id": formal_registry["document"]["experiment_id"],
            "registry_path": formal_registry["path"],
            "registry_sha256": formal_registry["sha256"],
            "slot": copy.deepcopy(registered_slot),
        }
    campaign_path = output_dir / "campaign.json"
    atomic_write_json(campaign_path, campaign)
    return campaign, campaign_path


def metadata_path_for(csv_path: Path) -> Path:
    return csv_path.with_suffix(".meta.json") if csv_path.suffix == ".csv" else Path(str(csv_path) + ".meta.json")


def parse_csv_snapshot(data: bytes, path: Path) -> List[dict]:
    try:
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))
    except UnicodeDecodeError as error:
        raise EvidenceError(f"cannot parse CSV {path}: {error}") from error
    require(bool(rows), f"empty benchmark CSV: {path}")
    return rows


def read_csv_rows_snapshot(path: Path) -> Tuple[List[dict], str]:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise EvidenceError(f"cannot read CSV {path}: {error}") from error
    rows = parse_csv_snapshot(data, path)
    return rows, sha256_bytes(data)


def read_csv_rows(path: Path) -> List[dict]:
    return read_csv_rows_snapshot(path)[0]


def sample_percentile(sorted_values: Sequence[float], fraction: float) -> float:
    require(bool(sorted_values), "sample percentile needs values")
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def recompute_row_summary(row: Mapping[str, str], repeats: int) -> dict:
    sample_tokens = row.get("samples_ms", "").split(";")
    require(len(sample_tokens) == repeats, "samples_ms count does not match repeats")
    try:
        samples = [float(token) for token in sample_tokens]
    except ValueError as error:
        raise EvidenceError("samples_ms contains a non-numeric value") from error
    require(all(math.isfinite(value) and value > 0.0 for value in samples), "samples_ms must be finite and positive")
    ordered = sorted(samples)
    mean = sum(samples) / len(samples)
    variance = sum((value - mean) ** 2 for value in samples) / len(samples)
    summary = {
        "samples_ms": samples,
        "min_ms": ordered[0],
        "p50_ms": sample_percentile(ordered, 0.50),
        "p90_ms": sample_percentile(ordered, 0.90),
        "p95_ms": sample_percentile(ordered, 0.95),
        "max_ms": ordered[-1],
        "cv": math.sqrt(variance) / mean if mean > 0.0 else 0.0,
    }
    for field in ("min_ms", "p50_ms", "p90_ms", "p95_ms", "max_ms", "cv"):
        try:
            reported = float(row.get(field, "nan"))
        except ValueError as error:
            raise EvidenceError(f"invalid reported summary field: {field}") from error
        require(math.isfinite(reported), f"reported {field} is not finite")
        require(
            math.isclose(reported, summary[field], rel_tol=5e-6, abs_tol=2e-6),
            f"reported {field} does not match recomputed samples: "
            f"{reported} != {summary[field]}",
        )
    return summary


def verify_evidence_row_summary(row: Mapping[str, Any], repeats: int) -> dict:
    samples = row.get("samples_ms")
    require(isinstance(samples, list) and len(samples) == repeats, "evidence raw sample count mismatch")
    require(
        all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0 for value in samples),
        "evidence raw samples must be finite and positive",
    )
    ordered = sorted(float(value) for value in samples)
    mean = sum(ordered) / len(ordered)
    variance = sum((value - mean) ** 2 for value in ordered) / len(ordered)
    summary = {
        "min_ms": ordered[0],
        "p50_ms": sample_percentile(ordered, 0.50),
        "p90_ms": sample_percentile(ordered, 0.90),
        "p95_ms": sample_percentile(ordered, 0.95),
        "max_ms": ordered[-1],
        "cv": math.sqrt(variance) / mean if mean > 0.0 else 0.0,
    }
    for field, recomputed in summary.items():
        require(
            math.isclose(float(row.get(field, float("nan"))), recomputed, rel_tol=1e-12, abs_tol=1e-12),
            f"evidence {field} does not match raw samples",
        )
    return summary


def validate_produced_rows(
    decision: Mapping[str, Any], role: str, session: int, rows: Sequence[Mapping[str, str]]
) -> List[dict]:
    benchmark = decision["benchmark"]
    expected_cases = set(benchmark["case_ids"])
    expected_caches = set(benchmark["cache_modes"])
    expected_keys = {
        (case_id, cache_mode, implementation)
        for case_id in expected_cases
        for cache_mode in expected_caches
        for implementation in EXPECTED_IMPLEMENTATIONS
    }
    observed_keys = {
        (row.get("case_id", ""), row.get("cache_mode", ""), row.get("implementation", ""))
        for row in rows
    }
    require(observed_keys == expected_keys, "produced CSV does not contain exact PF1-PF6 matrix")
    require(len(rows) == len(expected_keys), "produced CSV contains duplicate matrix rows")
    contract = decision["roles"][role]
    algorithm_tag = (
        "normalize=exact-divide"
        if role == "baseline"
        else "normalize=prepared-reciprocal"
    )
    selected: List[dict] = []
    by_case_cache: Dict[Tuple[str, str], Dict[str, Mapping[str, str]]] = {}
    for row in rows:
        require(row.get("schema_version") == str(benchmark["csv_schema_version"]), "CSV schema mismatch")
        require(row.get("mode") == "opencv_compare" and row.get("suite") == "pipeline", "CSV mode/suite mismatch")
        require(row.get("profile") == benchmark["profile"], "CSV profile mismatch")
        require(row.get("build_config", "").lower() == "release", "CSV is not Release")
        require(int(row.get("session", "0")) == session, "CSV session mismatch")
        require(int(row.get("ring_mib", "0")) == benchmark["ring_mib"], "CSV ring size mismatch")
        require(int(row.get("warmup", "-1")) == benchmark["warmup"], "CSV warmup mismatch")
        require(int(row.get("iters", "-1")) == benchmark["iters"], "CSV iters mismatch")
        require(int(row.get("repeats", "-1")) == benchmark["repeats"], "CSV repeats mismatch")
        require(int(row.get("threads", "-1")) == benchmark["threads"], "CSV threads mismatch")
        require(row.get("validation") == "pass", "benchmark correctness validation failed")
        require(row.get("status") in {"ok", "unstable"}, "unknown benchmark row status")
        recomputed = recompute_row_summary(row, int(benchmark["repeats"]))
        expected_status = "ok" if recomputed["cv"] <= float(decision["gates"]["cv_max"]) else "unstable"
        require(row.get("status") == expected_status, "row status does not match recomputed CV")
        require(row.get("numeric_contract") == contract["numeric_contract"], "numeric contract mismatch")
        require(
            row.get("oracle_contract") == contract["numeric_contract"],
            "oracle contract mismatch",
        )
        require(algorithm_tag in row.get("algorithm_path", ""), "algorithm path omits numeric contract")
        implementation = row["implementation"]
        expected_oracle_match = (
            "normalize-bitwise" if implementation == "opencv_explicit" else "bitwise"
        )
        require(
            row.get("oracle_match") == expected_oracle_match,
            f"{implementation} did not pass its frozen bitwise oracle",
        )
        require(
            row.get("oracle_checksum", "") == row.get("checksum", ""),
            f"{implementation} output checksum differs from its bitwise oracle",
        )
        if implementation in {"cvh_fused_scalar", "cvh_fused_auto"}:
            require(
                int(row.get("recipe_contract_version", "0")) == contract["recipe_contract_version"],
                "Recipe contract version mismatch",
            )
            require(row.get("recipe_id") not in {"", "not_reported"}, "Recipe id missing")
            require(int(row.get("recipe_fingerprint", "0")) > 0, "Recipe fingerprint missing")
        else:
            require(row.get("recipe_id") == "not_reported", "non-Recipe row reports Recipe id")
            require(int(row.get("recipe_contract_version", "-1")) == 0, "non-Recipe version must be zero")
            require(int(row.get("recipe_fingerprint", "-1")) == 0, "non-Recipe fingerprint must be zero")
        by_case_cache.setdefault((row["case_id"], row["cache_mode"]), {})[implementation] = row
        if implementation == benchmark["implementation"]:
            require(int(row.get("allocations_per_run", "-1")) == 0, "prepared run allocated")
            require(row.get("actual_route") != "unknown", "actual route is unknown")
            require(row.get("observed_isa") != "unknown", "observed ISA is unknown")
            selected_row = dict(row)
            selected_row["_recomputed"] = recomputed
            selected.append(selected_row)
    for key, implementations in by_case_cache.items():
        scalar = implementations["cvh_fused_scalar"]
        auto = implementations["cvh_fused_auto"]
        require(scalar["recipe_id"] == auto["recipe_id"], f"Recipe id mismatch for {key}")
        require(
            scalar["recipe_fingerprint"] == auto["recipe_fingerprint"],
            f"Recipe fingerprint mismatch for {key}",
        )
        require(scalar["checksum"] == auto["checksum"], f"Scalar/Auto checksum mismatch for {key}")
    require(len(selected) == len(expected_cases) * len(expected_caches), "missing selected rows")
    return selected


def verify_frozen_role(
    decision: Mapping[str, Any], role: str, identity: Mapping[str, Any]
) -> None:
    current_source = git_identity(Path(identity["source"]["root"]))
    for field in ("commit", "dirty", "source_state"):
        require(
            current_source[field] == identity["source"][field],
            f"{role} source identity changed after campaign freeze: {field}",
        )
    current_harness = harness_identity(
        Path(identity["source"]["root"]), decision["harness_files"]
    )
    require(
        current_harness["digest"] == identity["harness"]["digest"],
        f"{role} harness changed after campaign freeze",
    )
    require(
        sha256_file(Path(identity["binary"])) == identity["binary_sha256"],
        f"{role} binary changed after campaign freeze",
    )
    current_cache = read_cmake_cache(Path(identity["build_dir"]))
    require(
        current_cache["sha256"] == identity["build_cache"]["sha256"],
        f"{role} CMake cache changed after campaign freeze",
    )


def benchmark_environment(
    decision: Mapping[str, Any], campaign: Mapping[str, Any], role: str, command: Sequence[str]
) -> dict:
    identity = campaign["roles"][role]
    opencv = campaign["opencv"]
    contract = decision["roles"][role]
    manifest = Path(identity["source"]["root"]) / "benchmark/pipeline_model_input_cases.csv"
    values = identity["build_cache"]["values"]
    environment = os.environ.copy()
    environment.update(
        {
            "CVH_BENCHMARK_CVH_COMMIT": identity["source"]["commit"],
            "CVH_BENCHMARK_CVH_DIRTY": "true" if identity["source"]["dirty"] else "false",
            "CVH_BENCHMARK_CVH_SOURCE_STATE": identity["source"]["source_state"],
            "CVH_BENCHMARK_OPENCV_COMMIT": str(opencv["commit"]),
            "CVH_BENCHMARK_OPENCV_DIRTY": str(opencv["dirty"]).lower(),
            "CVH_BENCHMARK_OPENCV_SOURCE": str(opencv["source"]),
            "CVH_BENCHMARK_OPENCV_SOURCE_STATE": str(opencv["source_state"]),
            "CVH_BENCHMARK_OPENCV_BUILD_DIR": str(opencv["build_dir"]),
            "CVH_BENCHMARK_OPENCV_BUILD_STATE": str(opencv["build_state"]),
            "CVH_BENCHMARK_MANIFEST_STATE": sha256_file(manifest),
            "CVH_BENCHMARK_BINARY_STATE": identity["binary_sha256"],
            "CVH_BENCHMARK_CMAKE_OPTIONS": json.dumps(values, sort_keys=True, separators=(",", ":")),
            "CVH_BENCHMARK_COMMAND": shlex.join(command),
            "CVH_BENCHMARK_CPU_MODEL": campaign["device"]["cpu_model"],
            "CVH_BENCHMARK_DEVICE_ID": campaign["device"]["device_id"],
            "CVH_BENCHMARK_DEVICE_CLASS": campaign["device"]["device_class"],
            "CVH_BENCHMARK_PHYSICAL_DEVICE_FINGERPRINT": campaign["device"][
                "physical_device_fingerprint"
            ],
            "CVH_BENCHMARK_DEVICE_CLASS_FINGERPRINT": campaign["device"][
                "device_class_fingerprint"
            ],
            "CVH_BENCHMARK_NUMERIC_CONTRACT": contract["numeric_contract"],
        }
    )
    return environment


def validate_benchmark_metadata(
    decision: Mapping[str, Any],
    campaign: Mapping[str, Any],
    role: str,
    session: int,
    csv_path: Path,
    metadata: Mapping[str, Any],
) -> None:
    identity = campaign["roles"][role]
    benchmark = decision["benchmark"]
    require(metadata.get("metadata_schema_version") == 2, "metadata schema mismatch")
    require(metadata.get("mode") == "opencv_compare", "metadata mode mismatch")
    require(metadata.get("suite") == "pipeline", "metadata suite mismatch")
    require(metadata.get("profile") == "stable:both:cases=PF1+PF2+PF3+PF4+PF5+PF6", "metadata profile mismatch")
    require(metadata.get("numeric_contract") == decision["roles"][role]["numeric_contract"], "metadata numeric contract mismatch")
    for field in (
        "device_id",
        "device_class",
        "physical_device_fingerprint",
        "device_class_fingerprint",
    ):
        require(
            metadata.get(field) == campaign["device"][field],
            f"metadata {field} mismatch",
        )
    require(Path(str(metadata.get("output_csv", ""))).resolve() == csv_path.resolve(), "metadata output path mismatch")
    require(metadata.get("cvh_commit") == identity["source"]["commit"], "metadata commit mismatch")
    require(metadata.get("cvh_source_state") == identity["source"]["source_state"], "metadata source state mismatch")
    require(metadata.get("binary_state") == identity["binary_sha256"], "metadata binary state mismatch")
    require(str(metadata.get("cmake_build_type", "")).lower() == "release", "metadata build type mismatch")
    require(str(metadata.get("build_config", "")).lower() == "release", "metadata config mismatch")
    for field in ("warmup", "iters", "repeats", "threads", "ring_mib"):
        require(int(metadata.get(field, -1)) == int(benchmark[field]), f"metadata {field} mismatch")
    require(int(metadata.get("session", -1)) == session, "metadata session mismatch")


def produced_summary(rows: Sequence[Mapping[str, str]]) -> dict:
    summary: Dict[str, dict] = {}
    for row in rows:
        key = f"{row['case_id']}:{row['cache_mode']}"
        recomputed = row["_recomputed"]
        summary[key] = {
            "case_id": row["case_id"],
            "cache_mode": row["cache_mode"],
            "samples_ms": recomputed["samples_ms"],
            "min_ms": recomputed["min_ms"],
            "p50_ms": recomputed["p50_ms"],
            "p90_ms": recomputed["p90_ms"],
            "p95_ms": recomputed["p95_ms"],
            "max_ms": recomputed["max_ms"],
            "cv": recomputed["cv"],
            "checksum": row["checksum"],
            "oracle_contract": row["oracle_contract"],
            "oracle_checksum": row["oracle_checksum"],
            "oracle_match": row["oracle_match"],
            "recipe_id": row["recipe_id"],
            "recipe_contract_version": int(row["recipe_contract_version"]),
            "recipe_fingerprint": row["recipe_fingerprint"],
            "candidate_kernel": row["candidate_kernel"],
            "actual_kernel": row["actual_kernel"],
            "algorithm_path": row["algorithm_path"],
            "candidate_route": row["candidate_route"],
            "actual_route": row["actual_route"],
            "observed_isa": row["observed_isa"],
            "fallback_reason": row["fallback_reason"],
            "semantic_stages": row["semantic_stages"],
            "execution_groups": row["execution_groups"],
            "full_frame_intermediates": row["full_frame_intermediates"],
            "allocations_per_run": row["allocations_per_run"],
            "prepared_table_bytes": row["prepared_table_bytes"],
            "workspace_bytes": row["workspace_bytes"],
            "explicit_temporary_bytes": row["explicit_temporary_bytes"],
            "status": row["status"],
        }
    return summary


def produce_one(
    decision: Mapping[str, Any],
    campaign: Mapping[str, Any],
    campaign_path: Path,
    role: str,
    session: int,
    attempt: int,
    output_prefix: Path,
    *,
    producer_mode: str,
    sequence: int,
    attempt_sequence: int,
    previous_evidence_sha256: str,
) -> Path:
    require(role in ROLE_NAMES, f"invalid producer role: {role}")
    require(
        producer_mode in {"orchestrated", "standalone"},
        f"invalid producer mode: {producer_mode}",
    )
    if producer_mode == "orchestrated":
        require(sequence > 0, "orchestrated evidence requires a positive sequence")
        require(
            attempt_sequence in {1, 2},
            "orchestrated evidence requires attempt sequence 1 or 2",
        )
        require(
            previous_evidence_sha256.startswith(SHA256_PREFIX),
            "orchestrated evidence requires a previous chain hash",
        )
    else:
        require(sequence == 0, "standalone evidence cannot claim an orchestrated sequence")
        require(
            attempt_sequence == 0,
            "standalone evidence cannot claim an attempt sequence",
        )
        require(
            previous_evidence_sha256 == "not_applicable",
            "standalone evidence cannot claim an orchestrated chain",
        )
    benchmark = decision["benchmark"]
    require(1 <= session <= benchmark["sessions"], "session outside frozen range")
    require(attempt == session, "zero-retry policy requires attempt == session")
    identity = campaign["roles"][role]
    verify_frozen_role(decision, role, identity)
    csv_path = output_prefix.with_suffix(".csv")
    metadata_path = metadata_path_for(csv_path)
    evidence_path = output_prefix.with_suffix(".evidence.json")
    stdout_path = output_prefix.with_suffix(".stdout.txt")
    stderr_path = output_prefix.with_suffix(".stderr.txt")
    for path in (csv_path, metadata_path, evidence_path, stdout_path, stderr_path):
        require(not path.exists(), f"refusing to overwrite producer artifact: {path}")
    manifest = Path(identity["source"]["root"]) / "benchmark/pipeline_model_input_cases.csv"
    command = [
        identity["binary"],
        "--profile",
        benchmark["profile"],
    ]
    for case_id in benchmark["case_ids"]:
        command.extend(("--case", case_id))
    command.extend(
        (
            "--cache-mode",
            "both",
            "--warmup",
            str(benchmark["warmup"]),
            "--iters",
            str(benchmark["iters"]),
            "--repeats",
            str(benchmark["repeats"]),
            "--threads",
            str(benchmark["threads"]),
            "--session",
            str(session),
            "--ring-mib",
            str(benchmark["ring_mib"]),
            "--manifest",
            str(manifest),
            "--output",
            str(csv_path.resolve()),
        )
    )
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=benchmark_environment(decision, campaign, role, command),
    )
    atomic_write_text(stdout_path, completed.stdout)
    atomic_write_text(stderr_path, completed.stderr)
    if completed.returncode != 0:
        raise EvidenceError(
            f"{role} benchmark failed in session {session}: return code "
            f"{completed.returncode}; see {stderr_path}"
        )
    require(csv_path.is_file(), f"benchmark did not publish CSV: {csv_path}")
    require(metadata_path.is_file(), f"benchmark did not publish metadata: {metadata_path}")
    rows = read_csv_rows(csv_path)
    selected = validate_produced_rows(decision, role, session, rows)
    metadata = load_json(metadata_path)
    validate_benchmark_metadata(decision, campaign, role, session, csv_path, metadata)
    evidence = {
        "schema_version": 1,
        "status": "complete",
        "created_utc": utc_now(),
        "evidence_class": (
            campaign["evidence_class"]
            if producer_mode == "orchestrated"
            else "diagnostic"
        ),
        "producer_mode": producer_mode,
        "orchestration": {
            "sequence": sequence,
            "attempt_sequence": attempt_sequence,
            "previous_evidence_sha256": previous_evidence_sha256,
        },
        "campaign": {
            "path": str(campaign_path.resolve()),
            "sha256": sha256_file(campaign_path),
            "campaign_id": campaign["campaign_id"],
        },
        "decision": campaign["decision"],
        "device": campaign["device"],
        "role": role,
        "session": session,
        "attempt": attempt,
        "process_order": campaign["process_order"][session - 1],
        "numeric_contract": decision["roles"][role]["numeric_contract"],
        "recipe_contract_version": decision["roles"][role]["recipe_contract_version"],
        "source": identity["source"],
        "harness": identity["harness"],
        "build_cache": identity["build_cache"],
        "binary": {"path": identity["binary"], "sha256": identity["binary_sha256"]},
        "command": command,
        "artifacts": {
            "csv": str(csv_path.resolve()),
            "csv_sha256": sha256_file(csv_path),
            "metadata": str(metadata_path.resolve()),
            "metadata_sha256": sha256_file(metadata_path),
            "stdout": str(stdout_path.resolve()),
            "stdout_sha256": sha256_file(stdout_path),
            "stderr": str(stderr_path.resolve()),
            "stderr_sha256": sha256_file(stderr_path),
        },
        "rows": produced_summary(selected),
    }
    atomic_write_json(evidence_path, evidence)
    return evidence_path


def run_campaign(args: argparse.Namespace) -> int:
    decision = load_json(args.decision)
    validate_decision(decision)
    campaign, campaign_path = create_campaign(args, decision)
    output_dir = args.output_dir.resolve()
    chain_algorithm = str(campaign["chain_algorithm"])
    current_chain_hash = sha256_file(campaign_path)
    sequence = 0
    completed_attempts: List[dict] = []
    completed_evidence: List[dict] = []
    for session, order_text in enumerate(campaign["process_order"], start=1):
        attempt = session
        attempt_dir = output_dir / "raw" / f"attempt-{attempt:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        order = order_text.split(",")
        record: Dict[str, Any] = {
            "schema_version": 1,
            "producer_mode": "orchestrated",
            "chain_algorithm": chain_algorithm,
            "attempt": attempt,
            "session": session,
            "order": order,
            "chain_start_sha256": current_chain_hash,
            "started_utc": utc_now(),
            "status": "running",
            "evidence": [],
        }
        try:
            for attempt_sequence, role in enumerate(order, start=1):
                previous_evidence_sha256 = current_chain_hash
                sequence += 1
                prefix = attempt_dir / f"session-{session:02d}-{role}"
                evidence_path = produce_one(
                    decision,
                    campaign,
                    campaign_path,
                    role,
                    session,
                    attempt,
                    prefix,
                    producer_mode="orchestrated",
                    sequence=sequence,
                    attempt_sequence=attempt_sequence,
                    previous_evidence_sha256=previous_evidence_sha256,
                )
                evidence_sha256 = sha256_file(evidence_path)
                entry = {
                    "session": session,
                    "attempt": attempt,
                    "role": role,
                    "path": str(evidence_path.resolve()),
                    "sha256": evidence_sha256,
                    "sequence": sequence,
                    "attempt_sequence": attempt_sequence,
                    "previous_evidence_sha256": previous_evidence_sha256,
                }
                record["evidence"].append(entry)
                completed_evidence.append(copy.deepcopy(entry))
                current_chain_hash = evidence_sha256
            record["status"] = "complete"
            record["chain_end_sha256"] = current_chain_hash
            record["completed_utc"] = utc_now()
            attempt_path = attempt_dir / "attempt.json"
            atomic_write_json(attempt_path, record)
            completed_attempts.append(
                {
                    "session": session,
                    "attempt": attempt,
                    "order": order,
                    "path": str(attempt_path.resolve()),
                    "sha256": sha256_file(attempt_path),
                    "chain_start_sha256": record["chain_start_sha256"],
                    "chain_end_sha256": record["chain_end_sha256"],
                }
            )
        except Exception as error:
            record["status"] = "failed"
            record["chain_end_sha256"] = current_chain_hash
            record["failed_utc"] = utc_now()
            record["error"] = str(error)
            atomic_write_json(attempt_dir / "attempt.json", record)
            raise
    completion = {
        "schema_version": 1,
        "status": "complete",
        "producer_mode": "orchestrated",
        "completed_utc": utc_now(),
        "campaign": str(campaign_path.resolve()),
        "campaign_sha256": sha256_file(campaign_path),
        "session_count": decision["benchmark"]["sessions"],
        "attempt_count": decision["attempt_policy"]["maximum_attempts"],
        "chain": {
            "algorithm": chain_algorithm,
            "initial_sha256": sha256_file(campaign_path),
            "final_sha256": current_chain_hash,
        },
        "attempts": completed_attempts,
        "evidence": completed_evidence,
    }
    atomic_write_json(output_dir / "campaign-complete.json", completion)
    print(f"pipeline_normalize_cross_revision: campaign complete: {output_dir}")
    return 0


def run_producer(args: argparse.Namespace) -> int:
    decision = load_json(args.decision)
    validate_decision(decision)
    campaign_path = args.campaign.resolve()
    campaign = load_json(campaign_path)
    require(campaign.get("schema_version") == 1, "campaign schema mismatch")
    require(
        campaign.get("decision", {}).get("sha256") == sha256_file(args.decision.resolve()),
        "campaign decision hash mismatch",
    )
    evidence_path = produce_one(
        decision,
        campaign,
        campaign_path,
        args.role,
        args.session,
        args.attempt,
        args.output_prefix.resolve(),
        producer_mode="standalone",
        sequence=0,
        attempt_sequence=0,
        previous_evidence_sha256="not_applicable",
    )
    print(
        "pipeline_normalize_cross_revision: produced diagnostic standalone evidence: "
        f"{evidence_path}"
    )
    return 0


def verify_evidence_artifacts(
    evidence_path: Path, evidence: Mapping[str, Any]
) -> Dict[str, ArtifactSnapshot]:
    artifacts = evidence.get("artifacts")
    require(isinstance(artifacts, dict), "evidence artifact map missing")
    suffix = ".evidence.json"
    require(evidence_path.name.endswith(suffix), f"unexpected evidence filename: {evidence_path}")
    prefix = evidence_path.name[: -len(suffix)]
    expected_paths = {
        "csv": evidence_path.parent / f"{prefix}.csv",
        "metadata": evidence_path.parent / f"{prefix}.meta.json",
        "stdout": evidence_path.parent / f"{prefix}.stdout.txt",
        "stderr": evidence_path.parent / f"{prefix}.stderr.txt",
    }
    snapshots: Dict[str, ArtifactSnapshot] = {}
    for name in ("csv", "metadata", "stdout", "stderr"):
        declared = Path(str(artifacts.get(name, "")))
        require(declared.is_absolute(), f"evidence artifact path is not absolute: {name}")
        path = Path(os.path.abspath(os.path.normpath(str(declared))))
        expected = Path(
            os.path.abspath(os.path.normpath(str(expected_paths[name])))
        )
        require(
            path == expected and path.parent == expected.parent,
            f"evidence artifact escaped its attempt bundle: {name}: {path}",
        )
        require(
            not evidence_path.parent.is_symlink(),
            f"evidence attempt directory is symlinked: {evidence_path.parent}",
        )
        require(
            not path.is_symlink() and path.is_file(),
            f"evidence artifact missing, non-regular, or symlinked: {name}: {path}",
        )
        try:
            data = path.read_bytes()
        except OSError as error:
            raise EvidenceError(f"cannot snapshot evidence artifact {path}: {error}") from error
        digest = sha256_bytes(data)
        require(
            digest == artifacts.get(f"{name}_sha256"),
            f"evidence artifact hash mismatch: {path}",
        )
        snapshots[name] = ArtifactSnapshot(path=path, data=data, sha256=digest)
    return snapshots


def validate_orchestration_chain(
    campaign_dir: Path,
    decision: Mapping[str, Any],
    campaign: Mapping[str, Any],
    campaign_sha256: str,
    completion: Mapping[str, Any],
    attempt_records: Mapping[str, Mapping[str, Any]],
    attempt_hashes: Mapping[str, str],
    evidence_records: Mapping[str, Mapping[str, Any]],
    evidence_hashes: Mapping[str, str],
) -> Dict[Tuple[int, str], dict]:
    """Validate the complete orchestrator-owned attempt/evidence hash chain."""

    sessions = int(decision["benchmark"]["sessions"])
    maximum_attempts = int(decision["attempt_policy"]["maximum_attempts"])
    require(maximum_attempts == sessions, "zero-retry campaign must bind one attempt per session")
    require(
        int(decision["attempt_policy"]["maximum_retries"]) == 0,
        "orchestration validator only accepts the frozen zero-retry policy",
    )
    require(campaign.get("producer_mode") == "orchestrated", "campaign was not orchestrated")
    require(
        campaign.get("chain_algorithm") == ORCHESTRATION_CHAIN_ALGORITHM,
        "campaign chain algorithm mismatch",
    )
    require(
        campaign.get("process_order") == decision["benchmark"]["process_order"],
        "campaign process order differs from the frozen decision",
    )
    require(
        campaign.get("attempt_policy") == decision["attempt_policy"],
        "campaign attempt policy differs from the frozen decision",
    )
    require(
        campaign.get("evidence_class") in {"formal_device", "diagnostic"},
        "campaign evidence class is invalid",
    )
    formal_experiment = campaign.get("formal_experiment")
    if campaign.get("evidence_class") == "formal_device":
        require(isinstance(formal_experiment, dict), "formal campaign registry binding missing")
        require(
            formal_experiment.get("registry_type") == FORMAL_REGISTRY_TYPE,
            "formal campaign registry type mismatch",
        )
        require(
            formal_experiment.get("registry_schema_version") == 1,
            "formal campaign registry schema mismatch",
        )
        require_registry_token(
            formal_experiment.get("experiment_id"),
            "formal campaign experiment_id",
        )
        require_sha256(
            formal_experiment.get("registry_sha256"),
            "formal campaign registry hash",
        )
        require(
            isinstance(formal_experiment.get("slot"), dict),
            "formal campaign registry slot binding missing",
        )
        require(
            formal_experiment["slot"].get("campaign_id") == campaign.get("campaign_id"),
            "formal campaign id differs from its registry slot",
        )
    else:
        require(formal_experiment is None, "diagnostic campaign cannot claim a formal registry slot")

    campaign_path = (campaign_dir / "campaign.json").resolve()
    require(completion.get("schema_version") == 1, "campaign completion schema mismatch")
    require(completion.get("status") == "complete", "campaign is incomplete")
    require(
        completion.get("producer_mode") == "orchestrated",
        "campaign completion was not produced by orchestrate",
    )
    require(
        Path(str(completion.get("campaign", ""))).resolve() == campaign_path,
        "campaign completion path mismatch",
    )
    require(
        completion.get("campaign_sha256") == campaign_sha256,
        "campaign completion hash mismatch",
    )
    require(completion.get("session_count") == sessions, "campaign session count mismatch")
    require(completion.get("attempt_count") == maximum_attempts, "campaign attempt count mismatch")
    chain = completion.get("chain")
    require(isinstance(chain, dict), "campaign completion chain missing")
    require(
        chain.get("algorithm") == ORCHESTRATION_CHAIN_ALGORITHM,
        "campaign completion chain algorithm mismatch",
    )
    require(chain.get("initial_sha256") == campaign_sha256, "campaign chain initial hash mismatch")

    completion_attempts = completion.get("attempts")
    completion_evidence = completion.get("evidence")
    require(isinstance(completion_attempts, list), "campaign completion attempts missing")
    require(len(completion_attempts) == maximum_attempts, "campaign must bind all seven attempts")
    require(isinstance(completion_evidence, list), "campaign completion evidence missing")
    require(len(completion_evidence) == sessions * len(ROLE_NAMES), "campaign evidence count mismatch")

    expected_attempt_paths = {
        str((campaign_dir / "raw" / f"attempt-{session:02d}" / "attempt.json").resolve())
        for session in range(1, sessions + 1)
    }
    expected_evidence_paths = {
        str(
            (
                campaign_dir
                / "raw"
                / f"attempt-{session:02d}"
                / f"session-{session:02d}-{role}.evidence.json"
            ).resolve()
        )
        for session in range(1, sessions + 1)
        for role in ROLE_NAMES
    }
    require(set(attempt_records) == expected_attempt_paths, "attempt.json file set is incomplete or has extras")
    require(set(attempt_hashes) == expected_attempt_paths, "attempt hash set is incomplete or has extras")
    require(set(evidence_records) == expected_evidence_paths, "evidence file set is incomplete or has extras")
    require(set(evidence_hashes) == expected_evidence_paths, "evidence hash set is incomplete or has extras")

    current_chain_hash = campaign_sha256
    sequence = 0
    flattened_attempt_evidence: List[dict] = []
    evidence_by_key: Dict[Tuple[int, str], dict] = {}
    for session, completion_attempt in enumerate(completion_attempts, start=1):
        require(isinstance(completion_attempt, dict), "campaign attempt entry must be an object")
        attempt = session
        order_text = decision["benchmark"]["process_order"][session - 1]
        order = order_text.split(",")
        require(
            len(order) == len(ROLE_NAMES) and set(order) == set(ROLE_NAMES),
            f"invalid frozen process order for session {session}",
        )
        expected_attempt_path = str(
            (campaign_dir / "raw" / f"attempt-{attempt:02d}" / "attempt.json").resolve()
        )
        require(completion_attempt.get("session") == session, "completion attempt session mismatch")
        require(completion_attempt.get("attempt") == attempt, "completion attempt number mismatch")
        require(completion_attempt.get("order") == order, "completion attempt AB/BA order mismatch")
        require(
            str(Path(str(completion_attempt.get("path", ""))).resolve()) == expected_attempt_path,
            "completion attempt path mismatch",
        )
        require(
            completion_attempt.get("sha256") == attempt_hashes[expected_attempt_path],
            "completion attempt hash mismatch",
        )

        attempt_record = attempt_records[expected_attempt_path]
        require(attempt_record.get("schema_version") == 1, "attempt record schema mismatch")
        require(attempt_record.get("status") == "complete", "attempt record is incomplete")
        require(attempt_record.get("producer_mode") == "orchestrated", "attempt was not orchestrated")
        require(
            attempt_record.get("chain_algorithm") == ORCHESTRATION_CHAIN_ALGORITHM,
            "attempt chain algorithm mismatch",
        )
        require(attempt_record.get("session") == session, "attempt record session mismatch")
        require(attempt_record.get("attempt") == attempt, "attempt record number mismatch")
        require(attempt_record.get("order") == order, "attempt record AB/BA order mismatch")
        require(
            attempt_record.get("chain_start_sha256") == current_chain_hash,
            "attempt chain start mismatch",
        )
        require(
            completion_attempt.get("chain_start_sha256") == current_chain_hash,
            "completion attempt chain start mismatch",
        )
        attempt_evidence = attempt_record.get("evidence")
        require(isinstance(attempt_evidence, list), "attempt evidence list missing")
        require(len(attempt_evidence) == len(ROLE_NAMES), "attempt must bind exactly two evidence files")

        for attempt_sequence, role in enumerate(order, start=1):
            sequence += 1
            entry = attempt_evidence[attempt_sequence - 1]
            require(isinstance(entry, dict), "attempt evidence entry must be an object")
            expected_evidence_path = str(
                (
                    campaign_dir
                    / "raw"
                    / f"attempt-{attempt:02d}"
                    / f"session-{session:02d}-{role}.evidence.json"
                ).resolve()
            )
            evidence_sha256 = evidence_hashes[expected_evidence_path]
            require(entry.get("session") == session, "attempt evidence session mismatch")
            require(entry.get("attempt") == attempt, "attempt evidence number mismatch")
            require(entry.get("role") == role, "attempt evidence role order mismatch")
            require(
                str(Path(str(entry.get("path", ""))).resolve()) == expected_evidence_path,
                "attempt evidence path mismatch",
            )
            require(entry.get("sha256") == evidence_sha256, "attempt evidence hash mismatch")
            require(entry.get("sequence") == sequence, "global evidence sequence mismatch")
            require(
                entry.get("attempt_sequence") == attempt_sequence,
                "within-attempt evidence sequence mismatch",
            )
            require(
                entry.get("previous_evidence_sha256") == current_chain_hash,
                "attempt evidence previous hash mismatch",
            )

            evidence = evidence_records[expected_evidence_path]
            require(evidence.get("schema_version") == 1, "evidence schema mismatch")
            require(evidence.get("status") == "complete", "evidence is incomplete")
            require(evidence.get("producer_mode") == "orchestrated", "standalone evidence is diagnostic only")
            require(
                evidence.get("evidence_class") == campaign["evidence_class"],
                "evidence class differs from campaign",
            )
            evidence_campaign = evidence.get("campaign")
            require(isinstance(evidence_campaign, dict), "evidence campaign binding missing")
            require(evidence_campaign.get("sha256") == campaign_sha256, "evidence campaign hash mismatch")
            require(
                evidence_campaign.get("campaign_id") == campaign.get("campaign_id"),
                "evidence campaign id mismatch",
            )
            require(
                Path(str(evidence_campaign.get("path", ""))).resolve() == campaign_path,
                "evidence campaign path mismatch",
            )
            require(evidence.get("decision") == campaign.get("decision"), "evidence decision binding mismatch")
            require(evidence.get("session") == session, "evidence session mismatch")
            require(evidence.get("attempt") == attempt, "evidence attempt mismatch")
            require(evidence.get("role") == role, "evidence role mismatch")
            require(evidence.get("process_order") == order_text, "evidence AB/BA order mismatch")
            require(
                evidence.get("orchestration")
                == {
                    "sequence": sequence,
                    "attempt_sequence": attempt_sequence,
                    "previous_evidence_sha256": current_chain_hash,
                },
                "evidence orchestration chain mismatch",
            )
            require(
                evidence.get("numeric_contract") == decision["roles"][role]["numeric_contract"],
                "evidence numeric contract mismatch",
            )
            require(
                evidence.get("recipe_contract_version")
                == decision["roles"][role]["recipe_contract_version"],
                "evidence Recipe contract mismatch",
            )
            key = (session, role)
            require(key not in evidence_by_key, f"duplicate evidence pair: {key}")
            evidence_by_key[key] = dict(evidence)
            flattened_attempt_evidence.append(dict(entry))
            current_chain_hash = evidence_sha256

        require(
            attempt_record.get("chain_end_sha256") == current_chain_hash,
            "attempt chain end mismatch",
        )
        require(
            completion_attempt.get("chain_end_sha256") == current_chain_hash,
            "completion attempt chain end mismatch",
        )

    require(
        completion_evidence == flattened_attempt_evidence,
        "campaign completion evidence is not the ordered attempt evidence chain",
    )
    require(chain.get("final_sha256") == current_chain_hash, "campaign chain final hash mismatch")
    return evidence_by_key


def revalidate_raw_evidence(
    decision: Mapping[str, Any],
    campaign: Mapping[str, Any],
    session: int,
    role: str,
    evidence: Mapping[str, Any],
    artifacts: Mapping[str, ArtifactSnapshot],
) -> None:
    """Rebuild the evidence summary from bound raw CSV and metadata."""

    csv_artifact = artifacts["csv"]
    metadata_artifact = artifacts["metadata"]
    raw_rows = parse_csv_snapshot(csv_artifact.data, csv_artifact.path)
    selected = validate_produced_rows(decision, role, session, raw_rows)
    raw_metadata = parse_json_snapshot(metadata_artifact.data, metadata_artifact.path)
    validate_benchmark_metadata(
        decision,
        campaign,
        role,
        session,
        csv_artifact.path,
        raw_metadata,
    )
    recomputed_rows = produced_summary(selected)
    require(
        canonical_json_bytes(recomputed_rows)
        == canonical_json_bytes(evidence.get("rows")),
        f"evidence summary differs from raw CSV: session {session} {role}",
    )


def load_complete_campaign(
    campaign_dir: Path, decision: Mapping[str, Any], decision_path: Path
) -> dict:
    campaign_dir = campaign_dir.resolve()
    campaign_path = campaign_dir / "campaign.json"
    completion_path = campaign_dir / "campaign-complete.json"
    campaign, campaign_sha256 = load_json_snapshot(campaign_path)
    completion, completion_sha256 = load_json_snapshot(completion_path)
    require(campaign.get("schema_version") == 1, "campaign schema mismatch")
    require(
        campaign.get("decision", {}).get("sha256") == sha256_file(decision_path),
        "campaign uses another decision manifest",
    )
    raw_dir = campaign_dir / "raw"
    raw_attempt_paths = sorted(raw_dir.rglob("attempt.json"))
    raw_evidence_paths = sorted(raw_dir.rglob("*.evidence.json"))
    for path in (*raw_attempt_paths, *raw_evidence_paths):
        require(
            not path.is_symlink() and not path.parent.is_symlink(),
            f"campaign record is symlinked: {path}",
        )
    attempt_paths = [path.resolve() for path in raw_attempt_paths]
    evidence_paths = [path.resolve() for path in raw_evidence_paths]
    require(
        len({str(path) for path in attempt_paths}) == len(attempt_paths),
        "duplicate resolved attempt.json path",
    )
    require(
        len({str(path) for path in evidence_paths}) == len(evidence_paths),
        "duplicate resolved evidence path",
    )
    attempt_snapshots = {str(path): load_json_snapshot(path) for path in attempt_paths}
    evidence_snapshots = {str(path): load_json_snapshot(path) for path in evidence_paths}
    attempt_records = {path: snapshot[0] for path, snapshot in attempt_snapshots.items()}
    attempt_hashes = {path: snapshot[1] for path, snapshot in attempt_snapshots.items()}
    evidence_records = {path: snapshot[0] for path, snapshot in evidence_snapshots.items()}
    evidence_hashes = {path: snapshot[1] for path, snapshot in evidence_snapshots.items()}
    artifact_paths = {
        path: verify_evidence_artifacts(Path(path), evidence)
        for path, evidence in evidence_records.items()
    }
    evidence_by_key = validate_orchestration_chain(
        campaign_dir,
        decision,
        campaign,
        campaign_sha256,
        completion,
        attempt_records,
        attempt_hashes,
        evidence_records,
        evidence_hashes,
    )
    for (session, role), evidence in evidence_by_key.items():
        evidence_path = str(
            (
                campaign_dir
                / "raw"
                / f"attempt-{session:02d}"
                / f"session-{session:02d}-{role}.evidence.json"
            ).resolve()
        )
        paths = artifact_paths[evidence_path]
        revalidate_raw_evidence(
            decision, campaign, session, role, evidence, paths
        )
    return {
        "directory": str(campaign_dir.resolve()),
        "campaign_path": str(campaign_path.resolve()),
        "campaign_sha256": campaign_sha256,
        "completion_sha256": completion_sha256,
        "campaign": campaign,
        "completion": completion,
        "evidence": evidence_by_key,
    }


def validate_registered_campaign_set(
    registry_binding: Mapping[str, Any],
    campaigns: Sequence[Mapping[str, Any]],
) -> dict:
    registry = registry_binding["document"]
    slots = registry_binding["slots"]
    require(
        len(campaigns) == len(slots),
        "formal report must submit the exact two registered campaigns",
    )
    actual_campaign_ids = [item["campaign"].get("campaign_id") for item in campaigns]
    require(
        len(actual_campaign_ids) == len(set(actual_campaign_ids)),
        "formal report contains duplicate campaign ids",
    )
    require(
        set(actual_campaign_ids) == set(slots),
        "formal report campaign ids differ from the registered slot set",
    )
    for item in campaigns:
        campaign = item["campaign"]
        require(
            campaign.get("evidence_class") == "formal_device",
            "formal registry report cannot mix diagnostic campaigns",
        )
        campaign_id = str(campaign["campaign_id"])
        slot = slots[campaign_id]
        formal_experiment = campaign.get("formal_experiment")
        require(isinstance(formal_experiment, dict), "campaign registry binding missing")
        require(
            formal_experiment.get("registry_type") == FORMAL_REGISTRY_TYPE,
            "campaign registry type mismatch",
        )
        require(
            formal_experiment.get("registry_schema_version") == registry["schema_version"],
            "campaign registry schema mismatch",
        )
        require(
            formal_experiment.get("experiment_id") == registry["experiment_id"],
            "campaign experiment id mismatch",
        )
        require(
            formal_experiment.get("registry_sha256") == registry_binding["sha256"],
            "campaign registry hash mismatch",
        )
        require(formal_experiment.get("slot") == slot, "campaign registry slot binding mismatch")
        require(
            campaign.get("source_pair") == registry.get("source_pair"),
            "campaign source pair differs from registry",
        )
        require(
            formal_output_path_token(Path(str(item["directory"])))
            == slot["expected_output_path_token"],
            "campaign output path differs from registry slot",
        )
        device = campaign.get("device")
        require(isinstance(device, dict), "campaign device identity missing")
        for field in (
            "device_id",
            "device_class",
            "physical_device_fingerprint",
            "device_class_fingerprint",
        ):
            require(
                device.get(field) == slot[field],
                f"campaign {campaign_id} {field} differs from registry slot",
            )
    return {
        "status": "bound",
        "registry_type": FORMAL_REGISTRY_TYPE,
        "schema_version": registry["schema_version"],
        "experiment_id": registry["experiment_id"],
        "path": registry_binding["path"],
        "sha256": registry_binding["sha256"],
        "campaign_ids": sorted(slots),
    }


def geometric_mean(values: Sequence[float]) -> float:
    require(bool(values) and all(value > 0.0 for value in values), "geomean needs positive values")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def percentile(sorted_values: Sequence[float], fraction: float) -> float:
    require(bool(sorted_values), "percentile needs values")
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def paired_bootstrap_ci(values: Sequence[float], samples: int, seed: int) -> Tuple[float, float]:
    require(bool(values), "bootstrap needs paired values")
    rng = random.Random(seed)
    estimates = [
        geometric_mean([rng.choice(values) for _ in range(len(values))])
        for _ in range(samples)
    ]
    estimates.sort()
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def stable_identity(values: Iterable[Any], label: str) -> Any:
    unique = {str(value) for value in values}
    require(len(unique) == 1, f"mixed {label}: {sorted(unique)}")
    return next(iter(unique))


def normalized_cross_role_algorithm_path(value: str) -> str:
    return value.replace(
        "normalize=exact-divide", "normalize=<contract>"
    ).replace(
        "normalize=prepared-reciprocal", "normalize=<contract>"
    )


def evaluate_campaigns(
    decision: Mapping[str, Any], campaigns: Sequence[Mapping[str, Any]]
) -> Tuple[List[dict], List[dict], dict]:
    benchmark = decision["benchmark"]
    gates = decision["gates"]
    case_ids = benchmark["case_ids"]
    cache_modes = benchmark["cache_modes"]
    sessions = benchmark["sessions"]
    require(bool(campaigns), "at least one complete campaign is required")

    baseline_commits = {
        item["campaign"]["roles"]["baseline"]["source"]["commit"] for item in campaigns
    }
    candidate_commits = {
        item["campaign"]["roles"]["candidate"]["source"]["commit"] for item in campaigns
    }
    harness_pairs = {
        (
            item["campaign"]["roles"]["baseline"]["harness"]["digest"],
            item["campaign"]["roles"]["candidate"]["harness"]["digest"],
        )
        for item in campaigns
    }
    require(len(baseline_commits) == 1, "campaigns use different baseline commits")
    require(len(candidate_commits) == 1, "campaigns use different candidate commits")
    require(len(harness_pairs) == 1, "campaigns use different harness identities")
    harness_pair = next(iter(harness_pairs))
    require(harness_pair[0] == harness_pair[1], "baseline/candidate harness mismatch")

    all_rows: List[dict] = []
    device_rows: List[dict] = []
    for campaign_item in campaigns:
        campaign = campaign_item["campaign"]
        device = campaign["device"]
        evidence = campaign_item["evidence"]
        row_results: Dict[Tuple[str, str], dict] = {}
        for case_id in case_ids:
            for cache_mode in cache_modes:
                speedups: List[float] = []
                p95_speedups: List[float] = []
                cvs: List[float] = []
                baseline_rows: List[Mapping[str, Any]] = []
                candidate_rows: List[Mapping[str, Any]] = []
                key = f"{case_id}:{cache_mode}"
                for session in range(1, sessions + 1):
                    baseline = evidence[(session, "baseline")]["rows"][key]
                    candidate = evidence[(session, "candidate")]["rows"][key]
                    baseline_summary = verify_evidence_row_summary(
                        baseline, int(benchmark["repeats"])
                    )
                    candidate_summary = verify_evidence_row_summary(
                        candidate, int(benchmark["repeats"])
                    )
                    speedups.append(
                        baseline_summary["p50_ms"] / candidate_summary["p50_ms"]
                    )
                    p95_speedups.append(
                        baseline_summary["p95_ms"] / candidate_summary["p95_ms"]
                    )
                    cvs.extend((baseline_summary["cv"], candidate_summary["cv"]))
                    baseline_rows.append(baseline)
                    candidate_rows.append(candidate)

                baseline_checksum = stable_identity(
                    (row["checksum"] for row in baseline_rows),
                    f"{device['device_id']} {key} baseline checksum",
                )
                candidate_checksum = stable_identity(
                    (row["checksum"] for row in candidate_rows),
                    f"{device['device_id']} {key} candidate checksum",
                )
                baseline_fingerprint = stable_identity(
                    (row["recipe_fingerprint"] for row in baseline_rows),
                    f"{device['device_id']} {key} baseline fingerprint",
                )
                candidate_fingerprint = stable_identity(
                    (row["recipe_fingerprint"] for row in candidate_rows),
                    f"{device['device_id']} {key} candidate fingerprint",
                )
                role_identities: Dict[str, Dict[str, Any]] = {}
                for role, rows in (("baseline", baseline_rows), ("candidate", candidate_rows)):
                    role_identities[role] = {}
                    for field in (
                        "recipe_id",
                        "recipe_contract_version",
                        "oracle_contract",
                        "oracle_checksum",
                        "oracle_match",
                        "candidate_kernel",
                        "actual_kernel",
                        "algorithm_path",
                        "candidate_route",
                        "actual_route",
                        "observed_isa",
                        "fallback_reason",
                        "semantic_stages",
                        "execution_groups",
                        "full_frame_intermediates",
                        "allocations_per_run",
                        "prepared_table_bytes",
                        "workspace_bytes",
                        "explicit_temporary_bytes",
                    ):
                        role_identities[role][field] = stable_identity(
                            (row[field] for row in rows),
                            f"{device['device_id']} {key} {role} {field}",
                        )
                for field in (
                    "recipe_id",
                    "oracle_match",
                    "candidate_kernel",
                    "actual_kernel",
                    "candidate_route",
                    "actual_route",
                    "observed_isa",
                    "fallback_reason",
                    "semantic_stages",
                    "execution_groups",
                    "full_frame_intermediates",
                    "allocations_per_run",
                    "prepared_table_bytes",
                    "workspace_bytes",
                    "explicit_temporary_bytes",
                ):
                    require(
                        role_identities["baseline"][field]
                        == role_identities["candidate"][field],
                        f"{device['device_id']} {key} cross-role {field} changed",
                    )
                require(
                    normalized_cross_role_algorithm_path(
                        str(role_identities["baseline"]["algorithm_path"])
                    )
                    == normalized_cross_role_algorithm_path(
                        str(role_identities["candidate"]["algorithm_path"])
                    ),
                    f"{device['device_id']} {key} algorithm path changed beyond Normalize contract",
                )
                numeric_pass = True
                numeric_reasons: List[str] = []
                if gates["require_cross_role_checksum_difference"] and baseline_checksum == candidate_checksum:
                    numeric_pass = False
                    numeric_reasons.append("cross-role checksum did not change")
                if gates["require_recipe_fingerprint_difference"] and baseline_fingerprint == candidate_fingerprint:
                    numeric_pass = False
                    numeric_reasons.append("Recipe fingerprint did not change")
                median_speedup = statistics.median(speedups)
                median_p95_speedup = statistics.median(p95_speedups)
                seed_material = (
                    f"{device['physical_device_fingerprint']}:{case_id}:{cache_mode}"
                ).encode("utf-8")
                seed_offset = int(hashlib.sha256(seed_material).hexdigest()[:8], 16)
                ci_low, ci_high = paired_bootstrap_ci(
                    speedups,
                    int(gates["bootstrap_samples"]),
                    int(gates["bootstrap_seed"]) + seed_offset,
                )
                max_cv = max(cvs)
                stability_pass = max_cv <= float(gates["cv_max"])
                retention_pass = median_speedup >= float(gates["retention_speedup_min"])
                p95_pass = median_p95_speedup >= float(gates["candidate_p95_speedup_min"])
                benefit_pass = (
                    median_speedup >= float(gates["benefit_median_speedup_min"])
                    and ci_low >= float(gates["benefit_ci95_low_min"])
                )
                reasons = list(numeric_reasons)
                if not stability_pass:
                    reasons.append(f"max CV {max_cv:.3%} exceeds {float(gates['cv_max']):.3%}")
                if not retention_pass:
                    reasons.append(f"median speedup {median_speedup:.4f} below retention")
                if not p95_pass:
                    reasons.append(f"median p95 speedup {median_p95_speedup:.4f} below retention")
                row = {
                    "device_id": device["device_id"],
                    "device_class": device["device_class"],
                    "physical_device_fingerprint": device[
                        "physical_device_fingerprint"
                    ],
                    "device_class_fingerprint": device[
                        "device_class_fingerprint"
                    ],
                    "evidence_class": campaign["evidence_class"],
                    "case_id": case_id,
                    "cache_mode": cache_mode,
                    "session_count": sessions,
                    "session_speedups": speedups,
                    "median_speedup": median_speedup,
                    "geomean_speedup": geometric_mean(speedups),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "median_p95_speedup": median_p95_speedup,
                    "max_cv": max_cv,
                    "stability_gate": stability_pass,
                    "retention_gate": retention_pass,
                    "p95_gate": p95_pass,
                    "benefit_gate": benefit_pass,
                    "numeric_gate": numeric_pass,
                    "baseline_checksum": baseline_checksum,
                    "candidate_checksum": candidate_checksum,
                    "baseline_recipe_fingerprint": baseline_fingerprint,
                    "candidate_recipe_fingerprint": candidate_fingerprint,
                    "candidate_kernel": candidate_rows[0]["actual_kernel"],
                    "candidate_route": candidate_rows[0]["actual_route"],
                    "observed_isa": candidate_rows[0]["observed_isa"],
                    "reasons": reasons,
                }
                all_rows.append(row)
                row_results[(case_id, cache_mode)] = row

        device_reasons: List[str] = []
        for case_id in gates["positive_cases"]:
            rows = [row_results[(case_id, cache_mode)] for cache_mode in cache_modes]
            base_gates = all(
                row["stability_gate"]
                and row["retention_gate"]
                and row["p95_gate"]
                and row["numeric_gate"]
                for row in rows
            )
            benefit_gate = any(row["benefit_gate"] for row in rows)
            if not base_gates:
                device_reasons.append(f"{case_id} failed stability/retention/p95/numeric gate")
            if not benefit_gate:
                device_reasons.append(f"{case_id} has no cache mode meeting benefit gate")
        for case_id in gates["negative_control_cases"]:
            rows = [row_results[(case_id, cache_mode)] for cache_mode in cache_modes]
            if not all(
                row["stability_gate"]
                and row["retention_gate"]
                and row["p95_gate"]
                and row["numeric_gate"]
                for row in rows
            ):
                device_reasons.append(f"{case_id} negative control failed retention")
        policy = decision["device_policy"]
        formal_eligible = (
            campaign["evidence_class"] == "formal_device"
            and device["target_os"] == policy["formal_target_os"]
            and device["target_arch"] in policy["formal_target_arches"]
        )
        device_rows.append(
            {
                "device_id": device["device_id"],
                "device_class": device["device_class"],
                "physical_device_fingerprint": device[
                    "physical_device_fingerprint"
                ],
                "device_class_fingerprint": device[
                    "device_class_fingerprint"
                ],
                "cpu_model": device["cpu_model"],
                "target_os": device["target_os"],
                "target_arch": device["target_arch"],
                "evidence_class": campaign["evidence_class"],
                "formal_eligible": formal_eligible,
                "performance_gate": not device_reasons,
                "reasons": device_reasons,
            }
        )

    formal_devices = [row for row in device_rows if row["formal_eligible"]]
    distinct_devices = {
        row["physical_device_fingerprint"] for row in formal_devices
    }
    distinct_classes = {
        row["device_class_fingerprint"] for row in formal_devices
    }
    device_policy = decision["device_policy"]
    enough_devices = len(distinct_devices) >= int(device_policy["minimum_distinct_devices"])
    enough_classes = len(distinct_classes) >= int(device_policy["minimum_distinct_device_classes"])
    each_passes = bool(formal_devices) and all(row["performance_gate"] for row in formal_devices)
    if enough_devices and enough_classes and each_passes:
        performance_status = "pass"
    elif enough_devices and enough_classes:
        performance_status = "fail"
    else:
        performance_status = "blocked"
    summary = {
        "baseline_commit": next(iter(baseline_commits)),
        "candidate_commit": next(iter(candidate_commits)),
        "harness_sha256": harness_pair[0],
        "formal_device_count": len(distinct_devices),
        "formal_device_class_count": len(distinct_classes),
        "device_count_gate": enough_devices,
        "device_class_gate": enough_classes,
        "each_device_gate": each_passes,
        "performance_status": performance_status,
    }
    return all_rows, device_rows, summary


def external_gate_context(
    decision: Mapping[str, Any],
    campaigns: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> dict:
    candidate_states = {
        item["campaign"]["roles"]["candidate"]["source"]["source_state"]
        for item in campaigns
    }
    harnesses = {
        item["campaign"]["roles"]["candidate"]["harness"]["digest"]
        for item in campaigns
    }
    manifest_hashes = {
        item["campaign"]["roles"]["candidate"]["harness"]["files"][
            "benchmark/pipeline_model_input_cases.csv"
        ]
        for item in campaigns
    }
    require(len(candidate_states) == 1, "external gates saw mixed candidate source states")
    require(len(harnesses) == 1, "external gates saw mixed candidate harnesses")
    require(len(manifest_hashes) == 1, "external gates saw mixed case manifests")
    subjects: Dict[str, dict] = {}
    for item in campaigns:
        campaign = item["campaign"]
        device = campaign["device"]
        if campaign["evidence_class"] != "formal_device":
            continue
        subject = {
            "device_id": device["device_id"],
            "device_class": device["device_class"],
            "physical_device_fingerprint": device[
                "physical_device_fingerprint"
            ],
            "device_class_fingerprint": device[
                "device_class_fingerprint"
            ],
            "target_os": device["target_os"],
            "target_arch": device["target_arch"],
            "binary_sha256": campaign["roles"]["candidate"]["binary_sha256"],
        }
        previous = subjects.get(device["device_id"])
        require(
            previous is None or previous == subject,
            f"formal device has mixed candidate binary identity: {device['device_id']}",
        )
        subjects[device["device_id"]] = subject
    return {
        "candidate_commit": summary["candidate_commit"],
        "candidate_source_state": next(iter(candidate_states)),
        "harness_sha256": next(iter(harnesses)),
        "manifest_sha256": next(iter(manifest_hashes)),
        "numeric_contract": decision["roles"]["candidate"]["numeric_contract"],
        "recipe_contract_version": decision["roles"]["candidate"][
            "recipe_contract_version"
        ],
        "subjects": subjects,
    }


def resolve_external_artifacts(evidence_path: Path, value: Mapping[str, Any]) -> dict:
    entries = value.get("artifacts")
    require(isinstance(entries, list) and entries, "external evidence artifacts missing")
    artifacts: Dict[str, dict] = {}
    for entry in entries:
        require(isinstance(entry, dict), "external artifact entry must be an object")
        role = entry.get("role")
        require(isinstance(role, str) and role, "external artifact role missing")
        require(role not in artifacts, f"duplicate external artifact role: {role}")
        raw_path = entry.get("path")
        require(isinstance(raw_path, str) and raw_path, f"artifact path missing: {role}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = evidence_path.parent / path
        require(
            not path.is_symlink(),
            f"external artifact must not be a symlink: {role}: {path}",
        )
        path = path.resolve()
        require(path.is_file(), f"external artifact missing: {role}: {path}")
        expected = require_sha256(entry.get("sha256"), f"artifact {role} sha256")
        actual = sha256_file(path)
        require(actual == expected, f"external artifact hash mismatch: {role}: {path}")
        artifacts[role] = {"path": path, "sha256": actual}
    return artifacts


def artifact_for_role(artifacts: Mapping[str, dict], role: Any, label: str) -> dict:
    require(isinstance(role, str) and role in artifacts, f"{label} artifact role missing")
    return artifacts[role]


def validate_external_document_identity(
    document: Mapping[str, Any], kind: str, decision_sha256: str, context: Mapping[str, Any]
) -> None:
    require(document.get("schema_version") == 1, f"{kind} schema mismatch")
    require(document.get("kind") == kind, f"wrong external artifact kind: {kind}")
    require(document.get("decision_sha256") == decision_sha256, f"{kind} decision mismatch")
    require(document.get("candidate_commit") == context["candidate_commit"], f"{kind} candidate mismatch")
    require(
        document.get("candidate_source_state") == context["candidate_source_state"],
        f"{kind} source state mismatch",
    )
    require(document.get("harness_sha256") == context["harness_sha256"], f"{kind} harness mismatch")
    require(document.get("numeric_contract") == context["numeric_contract"], f"{kind} numeric contract mismatch")
    require(
        document.get("recipe_contract_version") == context["recipe_contract_version"],
        f"{kind} Recipe contract mismatch",
    )


def validate_assembly_gate(
    value: Mapping[str, Any],
    artifacts: Mapping[str, dict],
    decision: Mapping[str, Any],
    decision_sha256: str,
    context: Mapping[str, Any],
) -> None:
    subjects = value.get("subjects")
    require(isinstance(subjects, list) and subjects, "assembly subjects missing")
    observed_ids = {subject.get("device_id") for subject in subjects if isinstance(subject, dict)}
    require(observed_ids == set(context["subjects"]), "assembly subjects do not cover formal device binaries exactly")
    require(len(subjects) == len(observed_ids), "duplicate assembly subject")
    required_scopes = set(
        decision["external_gates"]["candidate_assembly"]["required_scopes"]
    )
    for subject in subjects:
        device_id = subject["device_id"]
        expected = context["subjects"][device_id]
        for field in (
            "device_class",
            "physical_device_fingerprint",
            "device_class_fingerprint",
            "target_os",
            "target_arch",
            "binary_sha256",
        ):
            require(subject.get(field) == expected[field], f"assembly {device_id} {field} mismatch")
        binary = artifact_for_role(
            artifacts, subject.get("binary_artifact_role"), f"assembly {device_id} binary"
        )
        require(binary["sha256"] == expected["binary_sha256"], f"assembly {device_id} binary artifact mismatch")
        raw = artifact_for_role(
            artifacts,
            subject.get("disassembly_artifact_role"),
            f"assembly {device_id} disassembly",
        )
        audit_artifact = artifact_for_role(
            artifacts, subject.get("audit_artifact_role"), f"assembly {device_id} audit"
        )
        audit = load_json(audit_artifact["path"])
        validate_external_document_identity(
            audit,
            "pipeline_normalize_assembly_audit",
            decision_sha256,
            context,
        )
        require(audit.get("device_id") == device_id, f"assembly audit device mismatch: {device_id}")
        require(audit.get("target_arch") == expected["target_arch"], f"assembly audit arch mismatch: {device_id}")
        require(audit.get("binary_sha256") == binary["sha256"], f"assembly audit binary mismatch: {device_id}")
        require(audit.get("disassembly_sha256") == raw["sha256"], f"assembly audit disassembly mismatch: {device_id}")
        scopes = audit.get("scopes")
        require(isinstance(scopes, list), f"assembly scopes missing: {device_id}")
        scope_names = {scope.get("scope") for scope in scopes if isinstance(scope, dict)}
        require(scope_names == required_scopes, f"assembly scope coverage mismatch: {device_id}")
        require(len(scopes) == len(scope_names), f"duplicate assembly scope: {device_id}")
        for scope in scopes:
            name = scope["scope"]
            symbols = scope.get("symbols")
            require(
                isinstance(symbols, list)
                and bool(symbols)
                and all(isinstance(item, str) and item for item in symbols),
                f"assembly symbols missing: {device_id}/{name}",
            )
            for field in (
                "normalize_hot_path_fdiv",
                "normalize_hot_path_frecpe",
                "normalize_hot_path_frecps",
            ):
                require(scope.get(field) == 0, f"assembly {device_id}/{name} has nonzero {field}")


def validate_model_quality_gate(
    value: Mapping[str, Any],
    artifacts: Mapping[str, dict],
    decision_sha256: str,
    context: Mapping[str, Any],
) -> None:
    quality = value.get("model_quality")
    require(isinstance(quality, dict), "model-quality binding missing")
    frozen_artifact = artifact_for_role(artifacts, quality.get("frozen_manifest_artifact_role"), "model-quality frozen manifest")
    dataset_artifact = artifact_for_role(artifacts, quality.get("dataset_manifest_artifact_role"), "model-quality dataset manifest")
    thresholds_artifact = artifact_for_role(artifacts, quality.get("thresholds_artifact_role"), "model-quality thresholds")
    results_artifact = artifact_for_role(artifacts, quality.get("results_artifact_role"), "model-quality results")
    frozen = load_json(frozen_artifact["path"])
    dataset = load_json(dataset_artifact["path"])
    thresholds = load_json(thresholds_artifact["path"])
    results = load_json(results_artifact["path"])
    for document, kind in (
        (frozen, "pipeline_normalize_model_quality_manifest"),
        (dataset, "pipeline_normalize_dataset_manifest"),
        (thresholds, "pipeline_normalize_quality_thresholds"),
        (results, "pipeline_normalize_quality_results"),
    ):
        validate_external_document_identity(document, kind, decision_sha256, context)
    require(frozen.get("dataset_manifest_sha256") == dataset_artifact["sha256"], "quality dataset manifest is not frozen")
    require(frozen.get("thresholds_sha256") == thresholds_artifact["sha256"], "quality thresholds are not frozen")
    require(
        results.get("frozen_manifest_sha256") == frozen_artifact["sha256"],
        "quality results were not evaluated against the bound frozen manifest",
    )
    dataset_id = dataset.get("dataset_id")
    require(isinstance(dataset_id, str) and dataset_id, "quality dataset id missing")
    require(int(dataset.get("sample_count", 0)) > 0, "quality dataset is empty")
    require(frozen.get("dataset_id") == dataset_id == results.get("dataset_id"), "quality dataset identity mismatch")
    model_bindings = quality.get("models")
    require(isinstance(model_bindings, list) and model_bindings, "quality model artifacts missing")
    model_ids: List[str] = []
    model_hashes: Dict[str, str] = {}
    for binding in model_bindings:
        require(isinstance(binding, dict), "quality model binding must be an object")
        model_id = binding.get("id")
        require(isinstance(model_id, str) and model_id, "quality model id missing")
        require(model_id not in model_hashes, f"duplicate quality model: {model_id}")
        artifact = artifact_for_role(artifacts, binding.get("artifact_role"), f"quality model {model_id}")
        model_ids.append(model_id)
        model_hashes[model_id] = artifact["sha256"]
    require(sorted(frozen.get("model_ids", [])) == sorted(model_ids), "frozen quality model ids mismatch")
    require(sorted(results.get("model_ids", [])) == sorted(model_ids), "quality result model ids mismatch")
    require(frozen.get("model_sha256") == model_hashes, "frozen quality model hashes mismatch")
    metric_rules = thresholds.get("metrics")
    observed = results.get("metrics")
    require(isinstance(metric_rules, list) and metric_rules, "quality thresholds contain no metrics")
    require(isinstance(observed, dict), "quality observed metrics missing")
    metric_ids: set[str] = set()
    for rule in metric_rules:
        require(isinstance(rule, dict), "quality metric rule must be an object")
        metric_id = rule.get("id")
        direction = rule.get("direction")
        limit = rule.get("limit")
        require(isinstance(metric_id, str) and metric_id and metric_id not in metric_ids, "invalid or duplicate quality metric id")
        require(direction in {"min", "max"}, f"invalid quality metric direction: {metric_id}")
        require(isinstance(limit, (int, float)) and math.isfinite(float(limit)), f"invalid quality metric limit: {metric_id}")
        value_observed = observed.get(metric_id)
        require(isinstance(value_observed, (int, float)) and math.isfinite(float(value_observed)), f"quality observation missing: {metric_id}")
        passed = float(value_observed) >= float(limit) if direction == "min" else float(value_observed) <= float(limit)
        require(passed, f"quality metric failed: {metric_id}")
        metric_ids.add(metric_id)
    require(set(observed) == metric_ids, "quality results contain an unfrozen metric set")


def require_close(value: Any, expected: float, label: str) -> None:
    try:
        observed = float(value)
    except (TypeError, ValueError) as error:
        raise EvidenceError(f"{label} is not numeric") from error
    require(math.isfinite(observed), f"{label} is not finite")
    require(
        math.isclose(observed, expected, rel_tol=5e-6, abs_tol=2e-6),
        f"{label} mismatch: {observed} != {expected}",
    )


def recompute_opencv_session(
    decision: Mapping[str, Any], session: int, rows: Sequence[Mapping[str, str]]
) -> Dict[Tuple[str, str], dict]:
    validate_produced_rows(decision, "candidate", session, rows)
    indexed = {
        (row["case_id"], row["cache_mode"], row["implementation"]): row
        for row in rows
    }
    metrics: Dict[Tuple[str, str], dict] = {}
    for case_id in decision["benchmark"]["case_ids"]:
        for cache_mode in decision["external_gates"][
            "opencv_equivalent_baseline"
        ]["required_cache_modes"]:
            auto = indexed[(case_id, cache_mode, "cvh_fused_auto")]
            opencv = indexed[(case_id, cache_mode, "opencv_explicit")]
            auto_summary = recompute_row_summary(
                auto, int(decision["benchmark"]["repeats"])
            )
            opencv_summary = recompute_row_summary(
                opencv, int(decision["benchmark"]["repeats"])
            )
            speedup = opencv_summary["p50_ms"] / auto_summary["p50_ms"]
            require_close(
                auto.get("speedup_vs_opencv"),
                speedup,
                f"OpenCV raw {case_id}/{cache_mode}/session-{session} speedup",
            )
            metrics[(case_id, cache_mode)] = {
                "speedup": speedup,
                "stable": (
                    auto_summary["cv"]
                    <= float(
                        decision["external_gates"]["opencv_equivalent_baseline"][
                            "cv_max"
                        ]
                    )
                    and opencv_summary["cv"]
                    <= float(
                        decision["external_gates"]["opencv_equivalent_baseline"][
                            "cv_max"
                        ]
                    )
                ),
                "auto": auto,
            }
    return metrics


def validate_opencv_bundle(
    bundle: Mapping[str, Any],
    artifacts: Mapping[str, dict],
    decision: Mapping[str, Any],
    context: Mapping[str, Any],
    expected_subject: Mapping[str, Any],
) -> None:
    device_id = expected_subject["device_id"]
    for field in (
        "device_id",
        "device_class",
        "physical_device_fingerprint",
        "device_class_fingerprint",
        "target_os",
        "target_arch",
        "binary_sha256",
    ):
        require(bundle.get(field) == expected_subject[field], f"OpenCV bundle {device_id} {field} mismatch")
    aggregate_artifact = artifact_for_role(artifacts, bundle.get("aggregate_csv_artifact_role"), f"OpenCV {device_id} aggregate")
    metadata_artifact = artifact_for_role(artifacts, bundle.get("aggregate_metadata_artifact_role"), f"OpenCV {device_id} aggregate metadata")
    report_artifact = artifact_for_role(artifacts, bundle.get("report_artifact_role"), f"OpenCV {device_id} report")
    metadata, metadata_snapshot_sha256 = load_json_snapshot(metadata_artifact["path"])
    require(
        metadata_snapshot_sha256 == metadata_artifact["sha256"],
        f"OpenCV {device_id} aggregate metadata changed while reading",
    )
    policy = decision["external_gates"]["opencv_equivalent_baseline"]
    require(metadata.get("evidence_class") == "formal", f"OpenCV {device_id} evidence is not formal")
    require(metadata.get("metadata_gate") == "pass", f"OpenCV {device_id} metadata gate failed")
    require(int(metadata.get("bootstrap_samples", 0)) >= int(decision["gates"]["bootstrap_samples"]), f"OpenCV {device_id} bootstrap count too small")
    require(float(metadata.get("cv_limit", float("inf"))) <= float(policy["cv_max"]), f"OpenCV {device_id} CV limit too weak")
    require(metadata.get("output_csv_sha256") == aggregate_artifact["sha256"], f"OpenCV {device_id} aggregate hash mismatch")
    require(metadata.get("output_md_sha256") == report_artifact["sha256"], f"OpenCV {device_id} report hash mismatch")
    inputs = metadata.get("inputs")
    require(isinstance(inputs, list) and len(inputs) >= int(policy["minimum_sessions"]), f"OpenCV {device_id} has too few sessions")
    artifact_hashes = {artifact["sha256"]: artifact for artifact in artifacts.values()}
    sessions: set[int] = set()
    raw_metadata_values: List[dict] = []
    raw_session_metrics: Dict[int, Dict[Tuple[str, str], dict]] = {}
    for item in inputs:
        require(isinstance(item, dict), f"OpenCV {device_id} input binding invalid")
        csv_digest = require_sha256(item.get("csv_sha256"), f"OpenCV {device_id} raw CSV sha256")
        metadata_digest = require_sha256(item.get("metadata_sha256"), f"OpenCV {device_id} raw metadata sha256")
        require(csv_digest in artifact_hashes, f"OpenCV {device_id} raw CSV artifact not bound")
        require(metadata_digest in artifact_hashes, f"OpenCV {device_id} raw metadata artifact not bound")
        raw_csv = artifact_hashes[csv_digest]["path"]
        raw_metadata, raw_metadata_snapshot_sha256 = load_json_snapshot(
            artifact_hashes[metadata_digest]["path"]
        )
        require(
            raw_metadata_snapshot_sha256 == metadata_digest,
            f"OpenCV {device_id} raw metadata changed while reading",
        )
        session = int(raw_metadata.get("session", 0))
        require(session > 0 and session not in sessions, f"OpenCV {device_id} duplicate/invalid session")
        sessions.add(session)
        require(raw_metadata.get("metadata_schema_version") == 2, f"OpenCV {device_id} raw metadata schema mismatch")
        require(str(raw_metadata.get("cvh_dirty", "")).lower() == "false", f"OpenCV {device_id} raw cvh source is dirty")
        require(str(raw_metadata.get("opencv_dirty", "")).lower() == "false", f"OpenCV {device_id} raw OpenCV source is dirty")
        require(raw_metadata.get("cvh_commit") == context["candidate_commit"], f"OpenCV {device_id} raw commit mismatch")
        require(raw_metadata.get("cvh_source_state") == context["candidate_source_state"], f"OpenCV {device_id} raw source mismatch")
        require(raw_metadata.get("binary_state") == expected_subject["binary_sha256"], f"OpenCV {device_id} raw binary mismatch")
        require(raw_metadata.get("manifest_state") == context["manifest_sha256"], f"OpenCV {device_id} raw manifest mismatch")
        require(raw_metadata.get("numeric_contract") == context["numeric_contract"], f"OpenCV {device_id} raw numeric contract mismatch")
        for field in (
            "device_id",
            "device_class",
            "physical_device_fingerprint",
            "device_class_fingerprint",
        ):
            require(
                raw_metadata.get(field) == expected_subject[field],
                f"OpenCV {device_id} raw {field} mismatch",
            )
        for field in ("warmup", "iters", "repeats", "threads", "ring_mib"):
            require(int(raw_metadata.get(field, -1)) == int(decision["benchmark"][field]), f"OpenCV {device_id} raw {field} mismatch")
        raw_rows, raw_csv_snapshot_sha256 = read_csv_rows_snapshot(raw_csv)
        require(
            raw_csv_snapshot_sha256 == csv_digest,
            f"OpenCV {device_id} raw CSV changed while reading",
        )
        raw_session_metrics[session] = recompute_opencv_session(
            decision, session, raw_rows
        )
        raw_metadata_values.append(raw_metadata)
    require(
        sessions == set(range(1, len(inputs) + 1)),
        f"OpenCV {device_id} sessions must be the contiguous prefix 1..N",
    )
    for field in (
        "opencv_commit",
        "opencv_source_state",
        "opencv_build_state",
        "opencv_version",
        "cmake_build_type",
        "build_config",
        "cmake_options",
        "cpu_model",
    ):
        stable_identity(
            (metadata_item.get(field, "") for metadata_item in raw_metadata_values),
            f"OpenCV {device_id} raw metadata {field}",
        )
    rows, aggregate_snapshot_sha256 = read_csv_rows_snapshot(
        aggregate_artifact["path"]
    )
    require(
        aggregate_snapshot_sha256 == aggregate_artifact["sha256"],
        f"OpenCV {device_id} aggregate CSV changed while reading",
    )
    expected_keys = {
        (case_id, cache_mode)
        for case_id in decision["benchmark"]["case_ids"]
        for cache_mode in policy["required_cache_modes"]
    }
    observed_keys = {(row.get("case_id"), row.get("cache_mode")) for row in rows}
    require(observed_keys == expected_keys and len(rows) == len(expected_keys), f"OpenCV {device_id} aggregate matrix mismatch")
    by_cache: Dict[str, List[float]] = {cache: [] for cache in policy["required_cache_modes"]}
    for row in rows:
        key = (row.get("case_id"), row.get("cache_mode"))
        session_metrics = [
            raw_session_metrics[session][key] for session in sorted(sessions)
        ]
        speedups = [metric["speedup"] for metric in session_metrics]
        stable_sessions = sum(metric["stable"] for metric in session_metrics)
        median_speedup = statistics.median(speedups)
        geomean_speedup = geometric_mean(speedups)
        bootstrap_seed = int(metadata.get("seed", 0)) + sum(
            ord(character) for character in key[0] + key[1]
        )
        ci_low, ci_high = paired_bootstrap_ci(
            speedups,
            int(metadata["bootstrap_samples"]),
            bootstrap_seed,
        )
        require(row.get("evidence_class") == "formal" and row.get("metadata_gate") == "pass", f"OpenCV {device_id} aggregate row is not formal")
        require(
            int(row.get("session_count", 0)) == len(sessions)
            and len(sessions) >= int(policy["minimum_sessions"]),
            f"OpenCV {device_id} row has wrong session count",
        )
        require(
            int(row.get("stable_sessions", -1)) == stable_sessions,
            f"OpenCV {device_id} {key[0]}/{key[1]} stable-session mismatch",
        )
        require(
            stable_sessions == len(sessions),
            f"OpenCV {device_id} {key[0]}/{key[1]} failed the raw CV gate",
        )
        reported_session_speedups = row.get(
            "session_speedups_vs_opencv", ""
        ).split(";")
        require(
            len(reported_session_speedups) == len(speedups),
            f"OpenCV {device_id} {key[0]}/{key[1]} session speedup count mismatch",
        )
        for index, (reported, recomputed) in enumerate(
            zip(reported_session_speedups, speedups), start=1
        ):
            require_close(
                reported,
                recomputed,
                f"OpenCV {device_id} {key[0]}/{key[1]} session-{index} speedup",
            )
        for field, recomputed in (
            ("median_speedup_vs_opencv", median_speedup),
            ("geomean_speedup_vs_opencv", geomean_speedup),
            ("ci95_low", ci_low),
            ("ci95_high", ci_high),
            ("min_speedup", min(speedups)),
            ("max_speedup", max(speedups)),
        ):
            require_close(
                row.get(field),
                recomputed,
                f"OpenCV {device_id} {key[0]}/{key[1]} aggregate {field}",
            )
        auto_rows = [metric["auto"] for metric in session_metrics]
        for field in (
            "numeric_contract",
            "recipe_id",
            "recipe_contract_version",
            "recipe_fingerprint",
            "candidate_kernel",
            "actual_kernel",
            "candidate_route",
            "actual_route",
            "observed_isa",
        ):
            expected_value = stable_identity(
                (auto[field] for auto in auto_rows),
                f"OpenCV {device_id} {key[0]}/{key[1]} raw {field}",
            )
            require(
                row.get(field) == expected_value,
                f"OpenCV {device_id} {key[0]}/{key[1]} aggregate {field} mismatch",
            )
        other_cache_mode = "streaming" if key[1] == "hot" else "hot"
        other_speedups = [
            raw_session_metrics[session][(key[0], other_cache_mode)]["speedup"]
            for session in sorted(sessions)
        ]
        predicate_pass = (
            stable_sessions == len(sessions)
            and median_speedup >= 1.20
            and ci_low >= 1.10
            and statistics.median(other_speedups) >= 0.90
        )
        require(
            row.get("predicate_gate") == ("pass" if predicate_pass else "fail"),
            f"OpenCV {device_id} {key[0]}/{key[1]} predicate gate mismatch",
        )
        require(
            median_speedup >= float(policy["main_case_non_regression_min"]),
            f"OpenCV {device_id} {key[0]}/{key[1]} regressed",
        )
        if key[0] in {"PF5", "PF6"}:
            require(
                auto_rows[0]["observed_isa"] == "neon",
                f"OpenCV {device_id} {key[0]} did not observe NEON",
            )
        by_cache[key[1]].append(geomean_speedup)
    for cache_mode, values in by_cache.items():
        require(geometric_mean(values) >= float(policy["family_geomean_speedup_min"]), f"OpenCV {device_id} {cache_mode} family gate failed")


def validate_opencv_gate(
    value: Mapping[str, Any],
    artifacts: Mapping[str, dict],
    decision: Mapping[str, Any],
    context: Mapping[str, Any],
) -> None:
    bundles = value.get("opencv_bundles")
    require(isinstance(bundles, list), "OpenCV evidence bundles missing")
    observed_ids = {bundle.get("device_id") for bundle in bundles if isinstance(bundle, dict)}
    require(observed_ids == set(context["subjects"]), "OpenCV bundles do not cover formal devices exactly")
    require(len(bundles) == len(observed_ids), "duplicate OpenCV device bundle")
    for bundle in bundles:
        validate_opencv_bundle(
            bundle,
            artifacts,
            decision,
            context,
            context["subjects"][bundle["device_id"]],
        )


def validate_external_gate(
    path: Path | None,
    gate_name: str,
    decision: Mapping[str, Any],
    decision_sha256: str,
    context: Mapping[str, Any],
) -> dict:
    if path is None:
        return {"status": "external_required", "path": "not_provided"}
    path = path.resolve()
    value, evidence_sha256 = load_json_snapshot(path)
    require(value.get("schema_version") == 2, f"{gate_name} evidence schema mismatch")
    require(value.get("gate") == gate_name, f"wrong external gate: {path}")
    require(value.get("decision_sha256") == decision_sha256, f"{gate_name} decision hash mismatch")
    require(value.get("status") in {"pass", "fail"}, f"{gate_name} status must be pass/fail")
    require(
        isinstance(value.get("created_utc"), str) and value.get("created_utc"),
        f"{gate_name} creation time missing",
    )
    candidate = value.get("candidate")
    require(isinstance(candidate, dict), f"{gate_name} candidate binding missing")
    for field in (
        "candidate_commit",
        "candidate_source_state",
        "harness_sha256",
        "manifest_sha256",
        "numeric_contract",
        "recipe_contract_version",
    ):
        require(candidate.get(field) == context[field], f"{gate_name} candidate {field} mismatch")
    tool = value.get("tool")
    require(isinstance(tool, dict), f"{gate_name} tool identity missing")
    require(isinstance(tool.get("id"), str) and tool.get("id"), f"{gate_name} tool id missing")
    require(isinstance(tool.get("version"), str) and tool.get("version"), f"{gate_name} tool version missing")
    require(isinstance(tool.get("command"), list) and tool.get("command") and all(isinstance(token, str) and token for token in tool["command"]), f"{gate_name} tool command missing")
    artifacts = resolve_external_artifacts(path, value)
    tool_artifact = artifact_for_role(
        artifacts, tool.get("artifact_role"), f"{gate_name} tool"
    )
    require(
        tool.get("sha256") == tool_artifact["sha256"],
        f"{gate_name} tool hash mismatch",
    )
    if value["status"] == "pass":
        validation_state = decision["external_gates"][gate_name].get(
            "pass_validation_state"
        )
        if validation_state.startswith("blocked_until_"):
            raise EvidenceError(
                f"{gate_name} pass is disabled by the frozen decision: "
                f"{validation_state}"
            )
        if gate_name == "candidate_assembly":
            validate_assembly_gate(value, artifacts, decision, decision_sha256, context)
        elif gate_name == "model_quality":
            validate_model_quality_gate(value, artifacts, decision_sha256, context)
        elif gate_name == "opencv_equivalent_baseline":
            validate_opencv_gate(value, artifacts, decision, context)
        else:
            raise EvidenceError(f"unknown external gate: {gate_name}")
    return {
        "status": value["status"],
        "path": str(path),
        "sha256": evidence_sha256,
        "artifact_count": len(artifacts),
    }


def render_aggregate_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    fields = [
        "device_id",
        "device_class",
        "physical_device_fingerprint",
        "device_class_fingerprint",
        "evidence_class",
        "case_id",
        "cache_mode",
        "session_count",
        "session_speedups",
        "median_speedup",
        "geomean_speedup",
        "ci95_low",
        "ci95_high",
        "median_p95_speedup",
        "max_cv",
        "stability_gate",
        "retention_gate",
        "p95_gate",
        "benefit_gate",
        "numeric_gate",
        "baseline_checksum",
        "candidate_checksum",
        "baseline_recipe_fingerprint",
        "candidate_recipe_fingerprint",
        "candidate_kernel",
        "candidate_route",
        "observed_isa",
        "reasons",
    ]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for source in rows:
        row = dict(source)
        row["session_speedups"] = ";".join(f"{value:.9f}" for value in source["session_speedups"])
        for field in (
            "median_speedup",
            "geomean_speedup",
            "ci95_low",
            "ci95_high",
            "median_p95_speedup",
            "max_cv",
        ):
            row[field] = f"{float(source[field]):.9f}"
        for field in ("stability_gate", "retention_gate", "p95_gate", "benefit_gate", "numeric_gate"):
            row[field] = "pass" if source[field] else "fail"
        row["reasons"] = "pass" if not source["reasons"] else "; ".join(source["reasons"])
        writer.writerow({field: row[field] for field in fields})
    return output.getvalue()


def render_report_markdown(
    decision: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    devices: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    external: Mapping[str, Mapping[str, Any]],
    release_status: str,
) -> str:
    lines = [
        "# Pipeline Normalize cross-revision decision",
        "",
        f"- Performance status: **{summary['performance_status']}**",
        f"- Release status: **{release_status}**",
        f"- Baseline: `{summary['baseline_commit']}`",
        f"- Candidate: `{summary['candidate_commit']}`",
        f"- Harness: `{summary['harness_sha256']}`",
        f"- Formal devices/classes: `{summary['formal_device_count']}` / "
        f"`{summary['formal_device_class_count']}`",
        "- Cross-device results are not averaged; every eligible device is judged independently.",
        "",
        "## Device decisions",
        "",
        "| Device | Class | Platform | Evidence | Performance | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for device in devices:
        reason = "pass" if not device["reasons"] else "; ".join(device["reasons"])
        lines.append(
            f"| {device['device_id']} | {device['device_class']} | "
            f"{device['target_os']}/{device['target_arch']} | {device['evidence_class']} | "
            f"{'pass' if device['performance_gate'] else 'fail'} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## Predicate results",
            "",
            "| Device | Case | Cache | Median | 95% CI | p95 speedup | Max CV | Benefit | Retention | Numeric |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['device_id']} | {row['case_id']} | {row['cache_mode']} | "
            f"{row['median_speedup']:.3f}x | [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] | "
            f"{row['median_p95_speedup']:.3f}x | {row['max_cv']:.2%} | "
            f"{'pass' if row['benefit_gate'] else 'fail'} | "
            f"{'pass' if row['retention_gate'] and row['p95_gate'] and row['stability_gate'] else 'fail'} | "
            f"{'pass' if row['numeric_gate'] else 'fail'} |"
        )
    lines.extend(["", "## External gates", ""])
    for gate_name, result in external.items():
        lines.append(f"- `{gate_name}`: **{result['status']}**; `{result['path']}`")
    lines.extend(
        [
            "",
            "A performance pass alone does not close the product decision. Assembly, model-quality, "
            "and equivalent OpenCV evidence remain independently machine-readable gates.",
            "",
        ]
    )
    return "\n".join(lines)


def publish_report_bundle(
    output_csv: Path,
    csv_text: str,
    output_md: Path,
    markdown: str,
    output_json: Path,
    decision_output: MutableMapping[str, Any],
    fail_after: str = "",
) -> None:
    for path in (output_csv, output_md, output_json):
        require(not path.exists(), f"refusing to overwrite report artifact: {path}")
    owned_outputs: List[Path] = []
    try:
        atomic_write_text(output_csv, csv_text)
        owned_outputs.append(output_csv)
        if fail_after == "csv":
            raise EvidenceError("injected report bundle failure after CSV")
        atomic_write_text(output_md, markdown)
        owned_outputs.append(output_md)
        if fail_after == "md":
            raise EvidenceError("injected report bundle failure after Markdown")
        decision_output["outputs"]["aggregate_csv_sha256"] = sha256_file(output_csv)
        decision_output["outputs"]["report_md_sha256"] = sha256_file(output_md)
        atomic_write_json(output_json, decision_output)
        owned_outputs.append(output_json)
    except Exception:
        for path in reversed(owned_outputs):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise


def run_report(args: argparse.Namespace) -> int:
    decision_path = args.decision.resolve()
    decision = load_json(decision_path)
    validate_decision(decision)
    campaign_dirs = [path.resolve() for path in args.campaign_dir]
    require(len(campaign_dirs) == len(set(campaign_dirs)), "duplicate campaign directory")
    campaigns = [load_complete_campaign(path, decision, decision_path) for path in campaign_dirs]
    has_formal_campaign = any(
        item["campaign"].get("evidence_class") == "formal_device" for item in campaigns
    )
    if has_formal_campaign:
        require(args.registry is not None, "formal report requires --registry")
        registry_binding = load_formal_experiment_registry(
            args.registry,
            decision,
            decision_path,
        )
        registry_summary = validate_registered_campaign_set(registry_binding, campaigns)
    else:
        require(args.registry is None, "formal registry cannot be attached to a diagnostic report")
        registry_summary = {"status": "not_applicable"}
    rows, devices, summary = evaluate_campaigns(decision, campaigns)
    decision_sha256 = sha256_file(decision_path)
    external_context = external_gate_context(decision, campaigns, summary)
    external = {
        "candidate_assembly": validate_external_gate(
            args.assembly_evidence,
            "candidate_assembly",
            decision,
            decision_sha256,
            external_context,
        ),
        "model_quality": validate_external_gate(
            args.model_quality_evidence,
            "model_quality",
            decision,
            decision_sha256,
            external_context,
        ),
        "opencv_equivalent_baseline": validate_external_gate(
            args.opencv_evidence,
            "opencv_equivalent_baseline",
            decision,
            decision_sha256,
            external_context,
        ),
    }
    external_statuses = {value["status"] for value in external.values()}
    if summary["performance_status"] == "fail" or "fail" in external_statuses:
        release_status = "fail"
    elif summary["performance_status"] == "pass" and external_statuses == {"pass"}:
        release_status = "pass"
    else:
        release_status = "blocked"
    output_csv = args.output_csv.resolve()
    output_md = args.output_md.resolve()
    output_json = args.output_json.resolve()
    csv_text = render_aggregate_csv(rows)
    markdown = render_report_markdown(decision, rows, devices, summary, external, release_status)
    decision_output = {
        "schema_version": 1,
        "decision_id": decision["decision_id"],
        "decision_manifest": str(decision_path),
        "decision_manifest_sha256": decision_sha256,
        "created_utc": utc_now(),
        "formal_experiment_registry": registry_summary,
        "campaigns": [
            {
                "directory": item["directory"],
                "campaign": item["campaign_path"],
                "campaign_sha256": item["campaign_sha256"],
                "completion": str(Path(item["directory"]) / "campaign-complete.json"),
                "completion_sha256": item["completion_sha256"],
            }
            for item in campaigns
        ],
        "performance": summary,
        "devices": devices,
        "external_gates": external,
        "release_status": release_status,
        "outputs": {
            "aggregate_csv": str(output_csv),
            "report_md": str(output_md),
        },
    }
    publish_report_bundle(
        output_csv,
        csv_text,
        output_md,
        markdown,
        output_json,
        decision_output,
    )
    print(
        "pipeline_normalize_cross_revision: "
        f"performance={summary['performance_status']} release={release_status}"
    )
    return 0 if release_status == "pass" else 1


def synthetic_campaign(decision: Mapping[str, Any], device_index: int) -> dict:
    sessions = decision["benchmark"]["sessions"]
    evidence: Dict[Tuple[int, str], dict] = {}
    for session in range(1, sessions + 1):
        for role in ROLE_NAMES:
            rows: Dict[str, dict] = {}
            for case_id in decision["benchmark"]["case_ids"]:
                for cache_mode in decision["benchmark"]["cache_modes"]:
                    positive = case_id != "PF3"
                    p50 = 1.0 if role == "baseline" else (0.85 if positive else 1.0)
                    samples = [p50] * int(decision["benchmark"]["repeats"])
                    rows[f"{case_id}:{cache_mode}"] = {
                        "case_id": case_id,
                        "cache_mode": cache_mode,
                        "samples_ms": samples,
                        "min_ms": p50,
                        "p50_ms": p50,
                        "p90_ms": p50,
                        "p95_ms": p50,
                        "max_ms": p50,
                        "cv": 0.0,
                        "checksum": f"{role}-{case_id}",
                        "oracle_contract": decision["roles"][role]["numeric_contract"],
                        "oracle_checksum": f"{role}-{case_id}",
                        "oracle_match": "bitwise",
                        "recipe_id": "cvh.model_input.packed_f32",
                        "recipe_contract_version": decision["roles"][role]["recipe_contract_version"],
                        "recipe_fingerprint": f"{role}-{case_id}-fingerprint",
                        "candidate_kernel": "synthetic-kernel",
                        "actual_kernel": "synthetic-kernel",
                        "algorithm_path": (
                            "synthetic|normalize=exact-divide"
                            if role == "baseline"
                            else "synthetic|normalize=prepared-reciprocal"
                        ),
                        "candidate_route": "neon",
                        "actual_route": "neon",
                        "observed_isa": "neon",
                        "fallback_reason": "none",
                        "semantic_stages": "4",
                        "execution_groups": "1",
                        "full_frame_intermediates": "0",
                        "allocations_per_run": "0",
                        "prepared_table_bytes": "0",
                        "workspace_bytes": "0",
                        "explicit_temporary_bytes": "0",
                        "status": "ok",
                    }
            evidence[(session, role)] = {"rows": rows}
    campaign = {
        "evidence_class": "formal_device",
        "device": {
            "device_id": f"synthetic-device-{device_index}",
            "device_class": f"synthetic-class-{device_index}",
            "physical_device_fingerprint": SHA256_PREFIX
            + f"{device_index:064x}",
            "device_class_fingerprint": SHA256_PREFIX
            + f"{device_index + 100:064x}",
            "cpu_model": f"synthetic-arm-{device_index}",
            "target_os": "linux",
            "target_arch": "aarch64",
        },
        "roles": {
            "baseline": {
                "source": {"commit": "1" * 40},
                "harness": {"digest": SHA256_PREFIX + "a" * 64},
            },
            "candidate": {
                "source": {"commit": "2" * 40},
                "harness": {"digest": SHA256_PREFIX + "a" * 64},
            },
        },
    }
    return {"campaign": campaign, "evidence": evidence}


def synthetic_produced_rows(
    decision: Mapping[str, Any], session: int, auto_p50: float, opencv_p50: float
) -> List[dict]:
    rows: List[dict] = []
    repeats = int(decision["benchmark"]["repeats"])
    contract = decision["roles"]["candidate"]
    for case_id in decision["benchmark"]["case_ids"]:
        for cache_mode in decision["benchmark"]["cache_modes"]:
            for implementation in sorted(EXPECTED_IMPLEMENTATIONS):
                p50 = (
                    opencv_p50
                    if implementation == "opencv_explicit"
                    else auto_p50
                )
                is_recipe = implementation in {
                    "cvh_fused_scalar",
                    "cvh_fused_auto",
                }
                checksum = (
                    f"opencv-{case_id}-{cache_mode}"
                    if implementation == "opencv_explicit"
                    else f"cvh-{case_id}-{cache_mode}"
                )
                rows.append(
                    {
                        "schema_version": str(
                            decision["benchmark"]["csv_schema_version"]
                        ),
                        "mode": "opencv_compare",
                        "suite": "pipeline",
                        "profile": "stable",
                        "build_config": "release",
                        "session": str(session),
                        "ring_mib": str(decision["benchmark"]["ring_mib"]),
                        "warmup": str(decision["benchmark"]["warmup"]),
                        "iters": str(decision["benchmark"]["iters"]),
                        "repeats": str(repeats),
                        "threads": str(decision["benchmark"]["threads"]),
                        "case_id": case_id,
                        "cache_mode": cache_mode,
                        "implementation": implementation,
                        "validation": "pass",
                        "status": "ok",
                        "numeric_contract": contract["numeric_contract"],
                        "oracle_contract": contract["numeric_contract"],
                        "oracle_checksum": checksum,
                        "oracle_match": (
                            "normalize-bitwise"
                            if implementation == "opencv_explicit"
                            else "bitwise"
                        ),
                        "checksum": checksum,
                        "recipe_id": (
                            "cvh.model_input.packed_f32"
                            if is_recipe
                            else "not_reported"
                        ),
                        "recipe_contract_version": str(
                            contract["recipe_contract_version"] if is_recipe else 0
                        ),
                        "recipe_fingerprint": "12345" if is_recipe else "0",
                        "algorithm_path": "synthetic|normalize=prepared-reciprocal",
                        "candidate_kernel": "synthetic-kernel",
                        "actual_kernel": "synthetic-kernel",
                        "candidate_route": "neon",
                        "actual_route": "neon",
                        "observed_isa": "neon",
                        "fallback_reason": "none",
                        "allocations_per_run": "0",
                        "min_ms": str(p50),
                        "p50_ms": str(p50),
                        "p90_ms": str(p50),
                        "p95_ms": str(p50),
                        "max_ms": str(p50),
                        "cv": "0",
                        "samples_ms": ";".join([str(p50)] * repeats),
                        "speedup_vs_opencv": str(opencv_p50 / p50),
                    }
                )
    return rows


def synthetic_orchestration_bundle(
    decision: Mapping[str, Any], campaign_dir: Path
) -> Dict[str, Any]:
    """Build an in-memory, structurally valid seven-attempt orchestration chain."""

    campaign_dir = campaign_dir.resolve()
    campaign_path = (campaign_dir / "campaign.json").resolve()
    campaign_sha256 = sha256_bytes(b"synthetic-campaign")
    synthetic_slot = {
        "campaign_id": "synthetic-orchestration",
        "device_id": "synthetic-device",
        "device_class": "synthetic-class",
        "physical_device_fingerprint": sha256_bytes(b"synthetic-physical-device"),
        "device_class_fingerprint": sha256_bytes(b"synthetic-device-class"),
        "expected_output_path_token": formal_output_path_token(campaign_dir),
    }
    campaign = {
        "schema_version": 1,
        "campaign_id": "synthetic-orchestration",
        "evidence_class": "formal_device",
        "producer_mode": "orchestrated",
        "chain_algorithm": ORCHESTRATION_CHAIN_ALGORITHM,
        "decision": {
            "decision_id": decision["decision_id"],
            "sha256": sha256_bytes(b"synthetic-decision"),
        },
        "process_order": copy.deepcopy(decision["benchmark"]["process_order"]),
        "attempt_policy": copy.deepcopy(decision["attempt_policy"]),
        "formal_experiment": {
            "registry_type": FORMAL_REGISTRY_TYPE,
            "registry_schema_version": 1,
            "experiment_id": "synthetic-experiment",
            "registry_path": str((campaign_dir.parent / "registry.json").resolve()),
            "registry_sha256": sha256_bytes(b"synthetic-registry"),
            "slot": synthetic_slot,
        },
    }
    attempt_records: Dict[str, dict] = {}
    attempt_hashes: Dict[str, str] = {}
    evidence_records: Dict[str, dict] = {}
    evidence_hashes: Dict[str, str] = {}
    completion_attempts: List[dict] = []
    completion_evidence: List[dict] = []
    current_chain_hash = campaign_sha256
    sequence = 0
    sessions = int(decision["benchmark"]["sessions"])
    for session in range(1, sessions + 1):
        attempt = session
        order_text = decision["benchmark"]["process_order"][session - 1]
        order = order_text.split(",")
        chain_start_sha256 = current_chain_hash
        attempt_entries: List[dict] = []
        for attempt_sequence, role in enumerate(order, start=1):
            sequence += 1
            evidence_path = str(
                (
                    campaign_dir
                    / "raw"
                    / f"attempt-{attempt:02d}"
                    / f"session-{session:02d}-{role}.evidence.json"
                ).resolve()
            )
            evidence_sha256 = sha256_bytes(f"synthetic-evidence-{sequence}".encode("utf-8"))
            entry = {
                "session": session,
                "attempt": attempt,
                "role": role,
                "path": evidence_path,
                "sha256": evidence_sha256,
                "sequence": sequence,
                "attempt_sequence": attempt_sequence,
                "previous_evidence_sha256": current_chain_hash,
            }
            evidence_records[evidence_path] = {
                "schema_version": 1,
                "status": "complete",
                "evidence_class": campaign["evidence_class"],
                "producer_mode": "orchestrated",
                "orchestration": {
                    "sequence": sequence,
                    "attempt_sequence": attempt_sequence,
                    "previous_evidence_sha256": current_chain_hash,
                },
                "campaign": {
                    "path": str(campaign_path),
                    "sha256": campaign_sha256,
                    "campaign_id": campaign["campaign_id"],
                },
                "decision": copy.deepcopy(campaign["decision"]),
                "role": role,
                "session": session,
                "attempt": attempt,
                "process_order": order_text,
                "numeric_contract": decision["roles"][role]["numeric_contract"],
                "recipe_contract_version": decision["roles"][role]["recipe_contract_version"],
            }
            evidence_hashes[evidence_path] = evidence_sha256
            attempt_entries.append(entry)
            completion_evidence.append(copy.deepcopy(entry))
            current_chain_hash = evidence_sha256

        attempt_path = str(
            (campaign_dir / "raw" / f"attempt-{attempt:02d}" / "attempt.json").resolve()
        )
        attempt_record = {
            "schema_version": 1,
            "status": "complete",
            "producer_mode": "orchestrated",
            "chain_algorithm": ORCHESTRATION_CHAIN_ALGORITHM,
            "session": session,
            "attempt": attempt,
            "order": order,
            "chain_start_sha256": chain_start_sha256,
            "chain_end_sha256": current_chain_hash,
            "evidence": attempt_entries,
        }
        attempt_sha256 = sha256_bytes(f"synthetic-attempt-{attempt}".encode("utf-8"))
        attempt_records[attempt_path] = attempt_record
        attempt_hashes[attempt_path] = attempt_sha256
        completion_attempts.append(
            {
                "session": session,
                "attempt": attempt,
                "order": order,
                "path": attempt_path,
                "sha256": attempt_sha256,
                "chain_start_sha256": chain_start_sha256,
                "chain_end_sha256": current_chain_hash,
            }
        )

    completion = {
        "schema_version": 1,
        "status": "complete",
        "producer_mode": "orchestrated",
        "campaign": str(campaign_path),
        "campaign_sha256": campaign_sha256,
        "session_count": sessions,
        "attempt_count": int(decision["attempt_policy"]["maximum_attempts"]),
        "chain": {
            "algorithm": ORCHESTRATION_CHAIN_ALGORITHM,
            "initial_sha256": campaign_sha256,
            "final_sha256": current_chain_hash,
        },
        "attempts": completion_attempts,
        "evidence": completion_evidence,
    }
    return {
        "campaign_dir": campaign_dir,
        "decision": decision,
        "campaign": campaign,
        "campaign_sha256": campaign_sha256,
        "completion": completion,
        "attempt_records": attempt_records,
        "attempt_hashes": attempt_hashes,
        "evidence_records": evidence_records,
        "evidence_hashes": evidence_hashes,
    }


def expect_orchestration_rejection(label: str, bundle: Mapping[str, Any]) -> None:
    try:
        validate_orchestration_chain(**bundle)
    except EvidenceError:
        return
    raise EvidenceError(f"orchestration self-test did not reject {label}")


def synthetic_registry_campaigns(
    decision: Mapping[str, Any], decision_sha256: str, root: Path
) -> Tuple[dict, List[dict]]:
    synthetic_diff_patch = (
        "diff --git a/include/cvh/pipeline/detail/normalize_arithmetic.hpp "
        "b/include/cvh/pipeline/detail/normalize_arithmetic.hpp\n"
    )
    source_pair = {
        "baseline_commit": "1" * 40,
        "candidate_commit": "2" * 40,
        "baseline_source_state": SHA256_PREFIX + "a" * 64,
        "candidate_source_state": SHA256_PREFIX + "b" * 64,
        "candidate_diff_sha256": sha256_bytes(synthetic_diff_patch.encode("utf-8")),
        "candidate_diff_patch": synthetic_diff_patch,
        "candidate_changed_paths": [
            "include/cvh/pipeline/detail/normalize_arithmetic.hpp"
        ],
        "lineage": "baseline-is-ancestor-of-candidate",
    }
    slots: List[dict] = []
    for index in (1, 2):
        output_path = (root / f"registered-output-{index}").resolve()
        physical_fingerprint = sha256_bytes(
            f"synthetic-physical-{index}".encode("utf-8")
        )
        class_fingerprint = sha256_bytes(
            f"synthetic-class-{index}".encode("utf-8")
        )
        probe = {
            "schema_version": 1,
            "probe_type": "cvh.pipeline-normalize.device",
            "created_utc": "2026-08-22T00:00:00+00:00",
            "device": {
                "device_id": f"synthetic-device-{index}",
                "device_class": f"synthetic-class-{index}",
                "physical_device_fingerprint": physical_fingerprint,
                "device_class_fingerprint": class_fingerprint,
            },
        }
        slots.append(
            {
                "campaign_id": f"synthetic-campaign-{index}",
                "device_id": f"synthetic-device-{index}",
                "device_class": f"synthetic-class-{index}",
                "physical_device_fingerprint": physical_fingerprint,
                "device_class_fingerprint": class_fingerprint,
                "device_probe_sha256": sha256_bytes(
                    json.dumps(probe, indent=2, sort_keys=True).encode("utf-8")
                    + b"\n"
                ),
                "device_probe": probe,
                "expected_output_path_token": formal_output_path_token(output_path),
            }
        )
    registry = {
        "schema_version": 1,
        "registry_type": FORMAL_REGISTRY_TYPE,
        "status": "frozen",
        "experiment_id": "synthetic-formal-experiment",
        "publication_requirement":
            "publish-registry-sha256-before-first-campaign",
        "decision": {
            "decision_id": decision["decision_id"],
            "sha256": decision_sha256,
        },
        "source_pair": source_pair,
        "slots": slots,
    }
    registry_sha256 = sha256_bytes(canonical_json_bytes(registry))
    binding = {
        "path": str((root / "formal-registry.json").resolve()),
        "sha256": registry_sha256,
        "document": registry,
        "slots": validate_formal_registry_document(registry, decision, decision_sha256),
    }
    campaigns: List[dict] = []
    for index, slot in enumerate(slots, start=1):
        campaigns.append(
            {
                "directory": str((root / f"registered-output-{index}").resolve()),
                "campaign": {
                    "campaign_id": slot["campaign_id"],
                    "evidence_class": "formal_device",
                    "formal_experiment": {
                        "registry_type": FORMAL_REGISTRY_TYPE,
                        "registry_schema_version": registry["schema_version"],
                        "experiment_id": registry["experiment_id"],
                        "registry_path": binding["path"],
                        "registry_sha256": registry_sha256,
                        "slot": copy.deepcopy(slot),
                    },
                    "source_pair": copy.deepcopy(source_pair),
                    "device": {
                        "device_id": slot["device_id"],
                        "device_class": slot["device_class"],
                        "physical_device_fingerprint": slot["physical_device_fingerprint"],
                        "device_class_fingerprint": slot["device_class_fingerprint"],
                    },
                },
            }
        )
    return binding, campaigns


def expect_registered_campaign_rejection(
    label: str,
    registry_binding: Mapping[str, Any],
    campaigns: Sequence[Mapping[str, Any]],
) -> None:
    try:
        validate_registered_campaign_set(registry_binding, campaigns)
    except EvidenceError:
        return
    raise EvidenceError(f"registry self-test did not reject {label}")


def expect_registry_document_rejection(
    label: str,
    registry: Mapping[str, Any],
    decision: Mapping[str, Any],
    decision_sha256: str,
) -> None:
    try:
        validate_formal_registry_document(registry, decision, decision_sha256)
    except EvidenceError:
        return
    raise EvidenceError(f"registry schema self-test did not reject {label}")


def run_self_test(args: argparse.Namespace) -> int:
    decision = load_json(args.decision.resolve())
    validate_decision(decision)
    weakened_mutations = (
        ("distinct commits", ("source_policy", "require_distinct_commits"), False),
        ("Release build", ("source_policy", "require_release_build"), False),
        (
            "checksum difference",
            ("gates", "require_cross_role_checksum_difference"),
            False,
        ),
        ("formal OS", ("device_policy", "formal_target_os"), "darwin"),
        (
            "assembly scope",
            ("external_gates", "candidate_assembly", "required_scopes"),
            ["fake"],
        ),
    )
    for label, path, replacement in weakened_mutations:
        weakened = copy.deepcopy(decision)
        target = weakened
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = replacement
        try:
            validate_decision(weakened)
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                f"decision self-test accepted weakened {label} policy"
            )
    positive = [synthetic_campaign(decision, 1), synthetic_campaign(decision, 2)]
    rows, devices, summary = evaluate_campaigns(decision, positive)
    require(summary["performance_status"] == "pass", "positive synthetic campaign did not pass")
    require(all(device["performance_gate"] for device in devices), "positive device gate failed")
    require(len(rows) == 24, "unexpected synthetic aggregate row count")

    raw_opencv_rows = synthetic_produced_rows(decision, 1, 10.0, 1.0)
    raw_opencv_metrics = recompute_opencv_session(
        decision, 1, raw_opencv_rows
    )
    require(
        math.isclose(raw_opencv_metrics[("PF1", "hot")]["speedup"], 0.1),
        "OpenCV raw-session self-test did not recompute the sample ratio",
    )
    forged_opencv_rows = copy.deepcopy(raw_opencv_rows)
    for row in forged_opencv_rows:
        if (
            row["case_id"] == "PF1"
            and row["cache_mode"] == "hot"
            and row["implementation"] == "cvh_fused_auto"
        ):
            row["speedup_vs_opencv"] = "2.0"
            break
    try:
        recompute_opencv_session(decision, 1, forged_opencv_rows)
    except EvidenceError:
        pass
    else:
        raise EvidenceError(
            "OpenCV raw-session self-test accepted a forged speedup"
        )

    relabeled_same_device = copy.deepcopy(positive)
    relabeled_same_device[1]["campaign"]["device"][
        "physical_device_fingerprint"
    ] = relabeled_same_device[0]["campaign"]["device"][
        "physical_device_fingerprint"
    ]
    relabeled_same_device[1]["campaign"]["device"][
        "device_class_fingerprint"
    ] = relabeled_same_device[0]["campaign"]["device"][
        "device_class_fingerprint"
    ]
    _, _, relabeled_summary = evaluate_campaigns(decision, relabeled_same_device)
    require(
        relabeled_summary["performance_status"] == "blocked",
        "free-text device labels satisfied the physical-device gate",
    )

    structural_mismatch = copy.deepcopy(positive)
    for session in range(1, decision["benchmark"]["sessions"] + 1):
        structural_mismatch[0]["evidence"][(session, "candidate")]["rows"][
            "PF1:hot"
        ]["actual_kernel"] = "unrelated-faster-kernel"
    try:
        evaluate_campaigns(decision, structural_mismatch)
    except EvidenceError:
        pass
    else:
        raise EvidenceError(
            "cross-role self-test accepted a candidate kernel change"
        )

    comparable_values = {
        key: "same"
        for key in (
            "CMAKE_BUILD_TYPE",
            "CMAKE_CXX_COMPILER",
            "CMAKE_CXX_COMPILER_ID",
            "CMAKE_CXX_COMPILER_VERSION",
            "CMAKE_CXX_COMPILER_TARGET",
            "CMAKE_CXX_FLAGS",
            "CMAKE_CXX_FLAGS_RELEASE",
            "CMAKE_EXE_LINKER_FLAGS",
            "CMAKE_EXE_LINKER_FLAGS_RELEASE",
            "CMAKE_INTERPROCEDURAL_OPTIMIZATION",
            "CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE",
            "CMAKE_LINKER",
            "CMAKE_AR",
            "CMAKE_RANLIB",
            "CMAKE_SYSROOT",
            "CMAKE_TOOLCHAIN_FILE",
            "CMAKE_GENERATOR",
            "CMAKE_MAKE_PROGRAM",
            "CMAKE_OSX_ARCHITECTURES",
            "CMAKE_OSX_DEPLOYMENT_TARGET",
            "CMAKE_OSX_SYSROOT",
            "CMAKE_SYSTEM_NAME",
            "CMAKE_SYSTEM_PROCESSOR",
            "CVH_BUILD_BENCHMARKS",
            "CVH_ENABLE_OPENCV_COMPARE",
            "CVH_ENABLE_OPTIMIZATION",
            "OpenCV_DIR",
        )
    }
    comparable_values.update(
        {
            "CMAKE_BUILD_TYPE": "Release",
            "CVH_BUILD_BENCHMARKS": "ON",
            "CVH_ENABLE_OPENCV_COMPARE": "ON",
            "CVH_ENABLE_OPTIMIZATION": "ON",
        }
    )
    comparable_identities = {
        "baseline": {
            "build_dir": "/synthetic/baseline",
            "source": {"commit": "1" * 40, "dirty": False},
            "harness": {"digest": SHA256_PREFIX + "a" * 64},
            "build_cache": {"values": copy.deepcopy(comparable_values)},
            "compiler_sha256": SHA256_PREFIX + "b" * 64,
            "toolchain_sha256": "not_set",
        },
        "candidate": {
            "build_dir": "/synthetic/candidate",
            "source": {"commit": "2" * 40, "dirty": False},
            "harness": {"digest": SHA256_PREFIX + "a" * 64},
            "build_cache": {"values": copy.deepcopy(comparable_values)},
            "compiler_sha256": SHA256_PREFIX + "b" * 64,
            "toolchain_sha256": "not_set",
        },
    }
    validate_role_identities(decision, comparable_identities, False)
    mismatched_flags = copy.deepcopy(comparable_identities)
    mismatched_flags["candidate"]["build_cache"]["values"][
        "CMAKE_CXX_FLAGS_RELEASE"
    ] = "-O0"
    try:
        validate_role_identities(decision, mismatched_flags, False)
    except EvidenceError:
        pass
    else:
        raise EvidenceError(
            "build-identity self-test accepted mismatched Release flags"
        )

    p95_failure = copy.deepcopy(positive)
    for session in range(1, decision["benchmark"]["sessions"] + 1):
        failed_row = p95_failure[0]["evidence"][(session, "candidate")]["rows"]["PF1:hot"]
        failed_row["samples_ms"] = [1.20] * int(decision["benchmark"]["repeats"])
        for field in ("min_ms", "p50_ms", "p90_ms", "p95_ms", "max_ms"):
            failed_row[field] = 1.20
        failed_row["cv"] = 0.0
    _, failed_devices, failed_summary = evaluate_campaigns(decision, p95_failure)
    require(failed_summary["performance_status"] == "fail", "p95 regression was not rejected")
    require(not failed_devices[0]["performance_gate"], "p95 regression did not fail device")

    numeric_failure = copy.deepcopy(positive)
    for session in range(1, decision["benchmark"]["sessions"] + 1):
        baseline_checksum = numeric_failure[1]["evidence"][(session, "baseline")]["rows"]["PF2:streaming"]["checksum"]
        numeric_failure[1]["evidence"][(session, "candidate")]["rows"]["PF2:streaming"]["checksum"] = baseline_checksum
    _, numeric_devices, numeric_summary = evaluate_campaigns(decision, numeric_failure)
    require(numeric_summary["performance_status"] == "fail", "numeric identity failure was not rejected")
    require(not numeric_devices[1]["performance_gate"], "numeric failure did not fail device")

    with tempfile.TemporaryDirectory(prefix="cvh-pipeline-normalize-selftest-") as temporary:
        temporary_path = Path(temporary)
        try:
            validate_candidate_changed_paths(
                decision, ["include/cvh/core/unrelated-performance-change.hpp"]
            )
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                "source-scope self-test accepted an unrelated product change"
            )
        unrelated_roots = []
        for index in (1, 2):
            root = temporary_path / f"unrelated-repo-{index}"
            source = root / "include/cvh/pipeline/detail/normalize_arithmetic.hpp"
            source.parent.mkdir(parents=True)
            run_checked(("git", "init", "-q", str(root)))
            source.write_text(f"synthetic-{index}\n", encoding="utf-8")
            run_checked(("git", "-C", str(root), "add", "."))
            run_checked(
                (
                    "git",
                    "-C",
                    str(root),
                    "-c",
                    "user.name=cvh-self-test",
                    "-c",
                    "user.email=cvh-self-test@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    f"synthetic-{index}",
                )
            )
            unrelated_roots.append(root)
        try:
            source_pair_identity(
                decision, unrelated_roots[0], unrelated_roots[1]
            )
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                "source-lineage self-test accepted unrelated repositories"
            )
        registry_binding, registered_campaigns = synthetic_registry_campaigns(
            decision,
            sha256_file(args.decision.resolve()),
            temporary_path,
        )
        validate_registered_campaign_set(registry_binding, registered_campaigns)

        one_slot_registry = copy.deepcopy(registry_binding["document"])
        one_slot_registry["slots"].pop()
        expect_registry_document_rejection(
            "a registry with fewer than two slots",
            one_slot_registry,
            decision,
            sha256_file(args.decision.resolve()),
        )

        missing_registered_campaign = copy.deepcopy(registered_campaigns)
        missing_registered_campaign.pop()
        expect_registered_campaign_rejection(
            "selective submission of one registered campaign",
            registry_binding,
            missing_registered_campaign,
        )

        duplicate_registered_campaign = copy.deepcopy(registered_campaigns)
        duplicate_registered_campaign[1] = copy.deepcopy(duplicate_registered_campaign[0])
        expect_registered_campaign_rejection(
            "duplicate campaign substituted for a registered slot",
            registry_binding,
            duplicate_registered_campaign,
        )

        changed_registry = copy.deepcopy(registry_binding)
        changed_registry["sha256"] = sha256_bytes(b"changed-registry")
        expect_registered_campaign_rejection(
            "campaigns bound to another registry hash",
            changed_registry,
            registered_campaigns,
        )

        orchestration = synthetic_orchestration_bundle(decision, temporary_path / "campaign")
        validate_orchestration_chain(**orchestration)

        missing_attempt = copy.deepcopy(orchestration)
        missing_attempt["attempt_records"].pop(next(iter(missing_attempt["attempt_records"])))
        expect_orchestration_rejection("a missing attempt.json", missing_attempt)

        unregistered_attempt = copy.deepcopy(orchestration)
        unregistered_attempt["completion"]["attempts"].pop()
        expect_orchestration_rejection(
            "a completion that omits one registered attempt", unregistered_attempt
        )

        wrong_attempt_hash = copy.deepcopy(orchestration)
        wrong_attempt_hash["completion"]["attempts"][0]["sha256"] = sha256_bytes(
            b"wrong-attempt"
        )
        expect_orchestration_rejection("an unbound attempt.json hash", wrong_attempt_hash)

        swapped_order = copy.deepcopy(orchestration)
        first_attempt = next(iter(swapped_order["attempt_records"].values()))
        first_attempt["evidence"].reverse()
        expect_orchestration_rejection("swapped AB/BA execution evidence", swapped_order)

        standalone_evidence = copy.deepcopy(orchestration)
        first_evidence = next(iter(standalone_evidence["evidence_records"].values()))
        first_evidence["producer_mode"] = "standalone"
        first_evidence["evidence_class"] = "diagnostic"
        expect_orchestration_rejection("standalone evidence in a formal chain", standalone_evidence)

        broken_chain = copy.deepcopy(orchestration)
        first_evidence = next(iter(broken_chain["evidence_records"].values()))
        first_evidence["orchestration"]["previous_evidence_sha256"] = sha256_bytes(
            b"wrong-previous"
        )
        expect_orchestration_rejection("a broken evidence hash chain", broken_chain)

        one_way_completion = copy.deepcopy(orchestration)
        one_way_completion["completion"]["evidence"].reverse()
        expect_orchestration_rejection(
            "completion evidence disconnected from attempt order", one_way_completion
        )

        snapshot_prefix = (
            temporary_path / "artifact-snapshot" / "session-01-candidate"
        )
        snapshot_paths = {
            "csv": snapshot_prefix.with_suffix(".csv"),
            "metadata": snapshot_prefix.with_suffix(".meta.json"),
            "stdout": snapshot_prefix.with_suffix(".stdout.txt"),
            "stderr": snapshot_prefix.with_suffix(".stderr.txt"),
        }
        snapshot_rows = synthetic_produced_rows(decision, 1, 1.0, 1.0)
        for row in snapshot_rows:
            row.update(
                {
                    "semantic_stages": "4",
                    "execution_groups": "1",
                    "full_frame_intermediates": "0",
                    "prepared_table_bytes": "0",
                    "workspace_bytes": "0",
                    "explicit_temporary_bytes": "0",
                }
            )
        selected_snapshot_rows = validate_produced_rows(
            decision, "candidate", 1, snapshot_rows
        )
        csv_output = io.StringIO()
        csv_writer = csv.DictWriter(
            csv_output, fieldnames=list(snapshot_rows[0]), lineterminator="\n"
        )
        csv_writer.writeheader()
        csv_writer.writerows(snapshot_rows)
        snapshot_device = {
            "device_id": "snapshot-device",
            "device_class": "snapshot-class",
            "physical_device_fingerprint": sha256_bytes(b"snapshot-device"),
            "device_class_fingerprint": sha256_bytes(b"snapshot-class"),
        }
        snapshot_identity = {
            "source": {
                "commit": "2" * 40,
                "source_state": sha256_bytes(b"snapshot-source"),
            },
            "binary_sha256": sha256_bytes(b"snapshot-binary"),
        }
        snapshot_campaign = {
            "device": snapshot_device,
            "roles": {"candidate": snapshot_identity},
        }
        snapshot_metadata = {
            "metadata_schema_version": 2,
            "mode": "opencv_compare",
            "suite": "pipeline",
            "profile": "stable:both:cases=PF1+PF2+PF3+PF4+PF5+PF6",
            "numeric_contract": decision["roles"]["candidate"][
                "numeric_contract"
            ],
            **snapshot_device,
            "output_csv": str(snapshot_paths["csv"].resolve()),
            "cvh_commit": snapshot_identity["source"]["commit"],
            "cvh_source_state": snapshot_identity["source"]["source_state"],
            "binary_state": snapshot_identity["binary_sha256"],
            "cmake_build_type": "Release",
            "build_config": "Release",
            "session": 1,
            **{
                field: decision["benchmark"][field]
                for field in ("warmup", "iters", "repeats", "threads", "ring_mib")
            },
        }
        snapshot_data = {
            "csv": csv_output.getvalue().encode("utf-8"),
            "metadata": canonical_json_bytes(snapshot_metadata),
            "stdout": b"snapshot stdout\n",
            "stderr": b"",
        }
        for name, path in snapshot_paths.items():
            atomic_write_bytes(path, snapshot_data[name])
        snapshot_evidence_path = snapshot_prefix.with_suffix(".evidence.json").resolve()
        snapshot_evidence = {
            "artifacts": {
                key: value
                for name, path in snapshot_paths.items()
                for key, value in (
                    (name, str(path.resolve())),
                    (f"{name}_sha256", sha256_bytes(snapshot_data[name])),
                )
            },
            "rows": produced_summary(selected_snapshot_rows),
        }
        artifact_snapshots = verify_evidence_artifacts(
            snapshot_evidence_path, snapshot_evidence
        )
        snapshot_paths["csv"].unlink()
        snapshot_paths["metadata"].unlink()
        atomic_write_text(snapshot_paths["csv"], "tampered,csv\n")
        atomic_write_text(snapshot_paths["metadata"], "{tampered-json\n")
        revalidate_raw_evidence(
            decision,
            snapshot_campaign,
            1,
            "candidate",
            snapshot_evidence,
            artifact_snapshots,
        )
        require(
            artifact_snapshots["csv"].data == snapshot_data["csv"]
            and artifact_snapshots["metadata"].data == snapshot_data["metadata"],
            "artifact snapshots changed after path replacement",
        )
        try:
            verify_evidence_artifacts(snapshot_evidence_path, snapshot_evidence)
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                "artifact snapshot self-test accepted replaced CSV/metadata paths"
            )

        external_tool = temporary_path / "external-tool.txt"
        atomic_write_text(external_tool, "frozen external tool\n")
        external_context = {
            "candidate_commit": "2" * 40,
            "candidate_source_state": SHA256_PREFIX + "3" * 64,
            "harness_sha256": SHA256_PREFIX + "4" * 64,
            "manifest_sha256": SHA256_PREFIX + "5" * 64,
            "numeric_contract": decision["roles"]["candidate"][
                "numeric_contract"
            ],
            "recipe_contract_version": decision["roles"]["candidate"][
                "recipe_contract_version"
            ],
            "subjects": {},
        }
        external_failure = {
            "schema_version": 2,
            "gate": "candidate_assembly",
            "status": "fail",
            "created_utc": utc_now(),
            "decision_sha256": sha256_file(args.decision.resolve()),
            "candidate": {
                key: external_context[key]
                for key in (
                    "candidate_commit",
                    "candidate_source_state",
                    "harness_sha256",
                    "manifest_sha256",
                    "numeric_contract",
                    "recipe_contract_version",
                )
            },
            "tool": {
                "id": "synthetic-external-tool",
                "version": "1",
                "command": ["synthetic-external-tool"],
                "artifact_role": "tool",
                "sha256": sha256_file(external_tool),
            },
            "artifacts": [
                {
                    "role": "tool",
                    "path": str(external_tool),
                    "sha256": sha256_file(external_tool),
                }
            ],
        }
        external_path = temporary_path / "external-fail.json"
        atomic_write_json(external_path, external_failure)
        require(
            validate_external_gate(
                external_path,
                "candidate_assembly",
                decision,
                sha256_file(args.decision.resolve()),
                external_context,
            )["status"]
            == "fail",
            "bound external failure evidence changed status",
        )
        disabled_external_pass = copy.deepcopy(external_failure)
        disabled_external_pass["status"] = "pass"
        disabled_external_pass_path = temporary_path / "external-disabled-pass.json"
        atomic_write_json(disabled_external_pass_path, disabled_external_pass)
        try:
            validate_external_gate(
                disabled_external_pass_path,
                "candidate_assembly",
                decision,
                sha256_file(args.decision.resolve()),
                external_context,
            )
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                "external-evidence self-test accepted a pass while the "
                "independent assembly validator is disabled"
            )
        disabled_quality_pass = copy.deepcopy(external_failure)
        disabled_quality_pass["gate"] = "model_quality"
        disabled_quality_pass["status"] = "pass"
        disabled_quality_path = temporary_path / "external-disabled-quality.json"
        atomic_write_json(disabled_quality_path, disabled_quality_pass)
        try:
            validate_external_gate(
                disabled_quality_path,
                "model_quality",
                decision,
                sha256_file(args.decision.resolve()),
                external_context,
            )
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                "external-evidence self-test accepted model-quality pass "
                "without a prefrozen evaluator"
            )
        invalid_external = copy.deepcopy(external_failure)
        invalid_external["artifacts"][0]["sha256"] = "sha256:bad"
        invalid_external_path = temporary_path / "external-invalid.json"
        atomic_write_json(invalid_external_path, invalid_external)
        try:
            validate_external_gate(
                invalid_external_path,
                "candidate_assembly",
                decision,
                sha256_file(args.decision.resolve()),
                external_context,
            )
        except EvidenceError:
            pass
        else:
            raise EvidenceError(
                "external-evidence self-test accepted an invalid artifact hash"
            )

        path = temporary_path / "atomic.json"
        atomic_write_json(path, {"ok": True})
        try:
            atomic_write_json(path, {"ok": False})
        except EvidenceError:
            pass
        else:
            raise EvidenceError("atomic writer overwrote an existing artifact")
        bundle_csv = temporary_path / "bundle.csv"
        bundle_md = temporary_path / "bundle.md"
        bundle_json = temporary_path / "bundle.json"
        try:
            publish_report_bundle(
                bundle_csv,
                "header\n",
                bundle_md,
                "report\n",
                bundle_json,
                {"outputs": {}},
                fail_after="md",
            )
        except EvidenceError:
            pass
        else:
            raise EvidenceError("injected report bundle failure did not fail")
        require(
            not any(path.exists() for path in (bundle_csv, bundle_md, bundle_json)),
            "failed report bundle left partial formal artifacts",
        )
    print("pipeline_normalize_cross_revision: self-test passed")
    return 0


def run_compare_output_self_test(args: argparse.Namespace) -> int:
    try:
        binary = args.binary.resolve(strict=True)
    except OSError as error:
        raise EvidenceError(f"cannot resolve compare benchmark binary: {error}") from error
    require(binary.is_file(), f"compare benchmark binary is not a file: {binary}")
    require(os.access(binary, os.X_OK), f"compare benchmark binary is not executable: {binary}")

    def run_compare(output_csv: Path) -> subprocess.CompletedProcess[str]:
        command = [
            str(binary),
            "--profile",
            "quick",
            "--case",
            "PF1",
            "--cache-mode",
            "hot",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--repeats",
            "1",
            "--ring-mib",
            "1",
            "--session",
            "1",
            "--output",
            str(output_csv),
        ]
        try:
            return subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired as error:
            raise EvidenceError("compare output self-test timed out") from error

    def require_no_random_temporaries(directory: Path) -> None:
        leftovers = sorted(
            path.name for path in directory.iterdir() if ".tmp." in path.name
        )
        require(
            not leftovers,
            "compare output self-test left random temporary files: "
            + ", ".join(leftovers),
        )

    with tempfile.TemporaryDirectory(
        prefix="cvh-pipeline-compare-output-selftest-"
    ) as temporary:
        root = Path(temporary)
        success_dir = root / "success"
        success_dir.mkdir()
        output_csv = success_dir / "pf1.csv"
        output_metadata = metadata_path_for(output_csv)

        fixed_csv_temporary = Path(str(output_csv) + ".tmp")
        fixed_metadata_temporary = Path(str(output_metadata) + ".tmp")
        csv_victim = success_dir / "fixed-csv-tmp-victim"
        metadata_victim = success_dir / "fixed-metadata-tmp-victim"
        try:
            fixed_csv_temporary.symlink_to(csv_victim)
            fixed_metadata_temporary.symlink_to(metadata_victim)
        except OSError as error:
            raise EvidenceError(
                f"cannot create dangling symlink for compare output self-test: {error}"
            ) from error

        completed = run_compare(output_csv)
        require(
            completed.returncode == 0,
            "compare benchmark failed with a fixed .tmp dangling symlink: "
            + completed.stderr.strip(),
        )
        for path, label in (
            (output_csv, "CSV"),
            (output_metadata, "metadata"),
        ):
            require(
                path.is_file() and not path.is_symlink() and path.stat().st_size > 0,
                f"compare benchmark did not publish a complete regular {label} file",
            )
        for link, victim, label in (
            (fixed_csv_temporary, csv_victim, "CSV"),
            (fixed_metadata_temporary, metadata_victim, "metadata"),
        ):
            require(link.is_symlink(), f"fixed {label} .tmp symlink was replaced")
            require(
                os.readlink(link) == str(victim),
                f"fixed {label} .tmp symlink target changed",
            )
            require(
                not os.path.lexists(victim),
                f"fixed {label} .tmp symlink was followed and created its victim",
            )

        rows = read_csv_rows(output_csv)
        require(len(rows) == 4, "quick PF1 compare CSV must contain four implementations")
        require(
            {row.get("implementation") for row in rows}
            == EXPECTED_IMPLEMENTATIONS,
            "quick PF1 compare CSV implementation matrix is incomplete",
        )
        for row in rows:
            require(
                row.get("case_id") == "PF1"
                and row.get("cache_mode") == "hot"
                and row.get("profile") == "quick"
                and row.get("session") == "1"
                and row.get("validation") == "pass"
                and bool(row.get("samples_ms")),
                "quick PF1 compare CSV contains an incomplete or invalid row",
            )
        metadata = load_json(output_metadata)
        require(
            metadata.get("metadata_schema_version") == 2
            and metadata.get("mode") == "opencv_compare"
            and metadata.get("suite") == "pipeline"
            and metadata.get("profile") == "quick:hot:cases=PF1"
            and metadata.get("output_csv") == str(output_csv)
            and metadata.get("warmup") == 0
            and metadata.get("iters") == 1
            and metadata.get("repeats") == 1
            and metadata.get("threads") == 1
            and metadata.get("session") == 1
            and metadata.get("ring_mib") == 1,
            "quick PF1 compare metadata is incomplete or inconsistent",
        )
        require_no_random_temporaries(success_dir)

        rejection_dir = root / "reject-final-symlink"
        rejection_dir.mkdir()
        rejection_csv = rejection_dir / "pf1.csv"
        rejection_metadata = metadata_path_for(rejection_csv)
        rejection_victim = rejection_dir / "final-output-victim"
        try:
            rejection_csv.symlink_to(rejection_victim)
        except OSError as error:
            raise EvidenceError(
                f"cannot create final-output dangling symlink: {error}"
            ) from error
        rejected = run_compare(rejection_csv)
        require(
            rejected.returncode != 0,
            "compare benchmark accepted a dangling final output symlink",
        )
        require(rejection_csv.is_symlink(), "dangling final output symlink was replaced")
        require(
            os.readlink(rejection_csv) == str(rejection_victim),
            "dangling final output symlink target changed",
        )
        require(
            not os.path.lexists(rejection_victim),
            "dangling final output symlink was followed and created its victim",
        )
        require(
            not os.path.lexists(rejection_metadata),
            "rejected compare run published metadata",
        )
        require_no_random_temporaries(rejection_dir)

    print("pipeline_normalize_cross_revision: compare output self-test passed")
    return 0


def run_probe_device(args: argparse.Namespace) -> int:
    identity = host_identity(args.device_id, args.device_class)
    output = {
        "schema_version": 1,
        "probe_type": "cvh.pipeline-normalize.device",
        "created_utc": utc_now(),
        "device": identity,
    }
    atomic_write_json(args.output.resolve(), output)
    print(
        "pipeline_normalize_cross_revision: device probe created: "
        f"{args.output.resolve()}"
    )
    return 0


def run_create_registry(args: argparse.Namespace) -> int:
    decision_path = args.decision.resolve()
    decision = load_json(decision_path)
    validate_decision(decision)
    source_pair = source_pair_identity(
        decision,
        args.baseline_source.resolve(),
        args.candidate_source.resolve(),
    )
    probes = [path.resolve() for path in args.device_probe]
    campaign_ids = list(args.slot_campaign_id)
    output_dirs = [path.resolve() for path in args.slot_output_dir]
    required_slots = int(decision["formal_experiment_registry"]["exact_slots"])
    require(
        len(probes) == len(campaign_ids) == len(output_dirs) == required_slots,
        "registry creation requires exactly two probes, campaign ids, and output directories",
    )
    slots: List[dict] = []
    for index, (probe_path, campaign_id, output_dir) in enumerate(
        zip(probes, campaign_ids, output_dirs), start=1
    ):
        probe, probe_sha256 = load_json_snapshot(probe_path)
        require(
            probe_sha256
            == sha256_bytes(
                json.dumps(probe, indent=2, sort_keys=True).encode("utf-8") + b"\n"
            ),
            f"device probe {index} is not in canonical producer form",
        )
        require(probe.get("schema_version") == 1, f"device probe {index} schema mismatch")
        require(
            probe.get("probe_type") == "cvh.pipeline-normalize.device",
            f"device probe {index} type mismatch",
        )
        device = probe.get("device")
        require(isinstance(device, dict), f"device probe {index} identity missing")
        require(
            device.get("target_os") == decision["device_policy"]["formal_target_os"]
            and device.get("target_arch")
            in decision["device_policy"]["formal_target_arches"],
            f"device probe {index} is not a formal ARM64 Linux target",
        )
        require_sha256(
            device.get("physical_device_fingerprint"),
            f"device probe {index} physical fingerprint",
        )
        require_sha256(
            device.get("device_class_fingerprint"),
            f"device probe {index} class fingerprint",
        )
        slots.append(
            {
                "campaign_id": campaign_id,
                "device_id": device.get("device_id"),
                "device_class": device.get("device_class"),
                "physical_device_fingerprint": device[
                    "physical_device_fingerprint"
                ],
                "device_class_fingerprint": device[
                    "device_class_fingerprint"
                ],
                "expected_output_path_token": formal_output_path_token(
                    output_dir
                ),
                "device_probe_sha256": probe_sha256,
                "device_probe": copy.deepcopy(probe),
            }
        )
    registry = {
        "schema_version": 1,
        "registry_type": FORMAL_REGISTRY_TYPE,
        "status": "frozen",
        "experiment_id": args.experiment_id,
        "created_utc": utc_now(),
        "publication_requirement": "publish-registry-sha256-before-first-campaign",
        "decision": {
            "decision_id": decision["decision_id"],
            "sha256": sha256_file(decision_path),
        },
        "source_pair": source_pair,
        "slots": slots,
    }
    validate_formal_registry_document(
        registry, decision, sha256_file(decision_path)
    )
    output = args.output.resolve()
    atomic_write_json(output, registry)
    print(
        "pipeline_normalize_cross_revision: formal registry created; publish this "
        f"digest before measurement: {sha256_file(output)}"
    )
    return 0


def default_decision_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "benchmark/pipeline_normalize_cross_revision_decision.json"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Produce/orchestrate/report Pipeline Normalize cross-revision evidence."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe = subparsers.add_parser(
        "probe-device",
        help="write a hardware-bound device identity before formal registration",
    )
    probe.add_argument("--device-id", required=True)
    probe.add_argument("--device-class", required=True)
    probe.add_argument("--output", required=True, type=Path)
    probe.set_defaults(handler=run_probe_device)

    registry = subparsers.add_parser(
        "create-registry",
        help="freeze the exact two formal device campaign slots before measurement",
    )
    registry.add_argument("--decision", type=Path, default=default_decision_path())
    registry.add_argument("--experiment-id", required=True)
    registry.add_argument("--baseline-source", required=True, type=Path)
    registry.add_argument("--candidate-source", required=True, type=Path)
    registry.add_argument("--device-probe", action="append", required=True, type=Path)
    registry.add_argument("--slot-campaign-id", action="append", required=True)
    registry.add_argument(
        "--slot-output-dir", action="append", required=True, type=Path
    )
    registry.add_argument("--output", required=True, type=Path)
    registry.set_defaults(handler=run_create_registry)

    orchestrate = subparsers.add_parser(
        "orchestrate", help="freeze two binary identities and run the seven-session AB/BA campaign"
    )
    orchestrate.add_argument("--decision", type=Path, default=default_decision_path())
    orchestrate.add_argument("--campaign-id", required=True)
    orchestrate.add_argument(
        "--registry",
        type=Path,
        help="pre-published formal experiment registry (required unless --diagnostic)",
    )
    orchestrate.add_argument(
        "--registry-slot",
        help="registered campaign_id to consume (required unless --diagnostic)",
    )
    orchestrate.add_argument("--baseline-source", required=True, type=Path)
    orchestrate.add_argument("--baseline-build", required=True, type=Path)
    orchestrate.add_argument("--candidate-source", required=True, type=Path)
    orchestrate.add_argument("--candidate-build", required=True, type=Path)
    orchestrate.add_argument("--opencv-source", type=Path)
    orchestrate.add_argument("--device-id", required=True)
    orchestrate.add_argument("--device-class", required=True)
    orchestrate.add_argument("--output-dir", required=True, type=Path)
    orchestrate.add_argument(
        "--diagnostic",
        action="store_true",
        help="allow dirty/non-Linux/non-ARM input but permanently label the campaign diagnostic",
    )
    orchestrate.add_argument(
        "--no-build",
        action="store_true",
        help="verify and run already-built binaries without invoking the incremental build",
    )
    orchestrate.set_defaults(handler=run_campaign)

    producer = subparsers.add_parser(
        "produce", help="produce one role/session artifact from an already-frozen campaign"
    )
    producer.add_argument("--decision", type=Path, default=default_decision_path())
    producer.add_argument("--campaign", required=True, type=Path)
    producer.add_argument("--role", required=True, choices=ROLE_NAMES)
    producer.add_argument("--session", required=True, type=int)
    producer.add_argument("--attempt", required=True, type=int)
    producer.add_argument("--output-prefix", required=True, type=Path)
    producer.set_defaults(handler=run_producer)

    report = subparsers.add_parser(
        "report", help="validate complete campaigns and enforce per-device paired gates"
    )
    report.add_argument("--decision", type=Path, default=default_decision_path())
    report.add_argument("--campaign-dir", action="append", required=True, type=Path)
    report.add_argument(
        "--registry",
        type=Path,
        help="pre-published registry required when reporting formal campaigns",
    )
    report.add_argument("--assembly-evidence", type=Path)
    report.add_argument("--model-quality-evidence", type=Path)
    report.add_argument("--opencv-evidence", type=Path)
    report.add_argument("--output-csv", required=True, type=Path)
    report.add_argument("--output-md", required=True, type=Path)
    report.add_argument("--output-json", required=True, type=Path)
    report.set_defaults(handler=run_report)

    self_test = subparsers.add_parser(
        "self-test", help="exercise positive and rejecting reporter paths without running benchmarks"
    )
    self_test.add_argument("--decision", type=Path, default=default_decision_path())
    self_test.set_defaults(handler=run_self_test)

    compare_output_self_test = subparsers.add_parser(
        "compare-output-self-test",
        help="exercise no-follow and no-replace output publication with a real compare binary",
    )
    compare_output_self_test.add_argument("--binary", required=True, type=Path)
    compare_output_self_test.set_defaults(handler=run_compare_output_self_test)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return int(args.handler(args))
    except EvidenceError as error:
        print(f"pipeline_normalize_cross_revision: error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("pipeline_normalize_cross_revision: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
