#!/usr/bin/env python3
"""Aggregate cvh Pipeline proof sessions without hiding unstable samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


RowKey = Tuple[str, str, str]
PredicateKey = Tuple[str, str]


FORMAL_IMPLEMENTATIONS = {
    "cvh_staged",
    "cvh_fused_scalar",
    "cvh_fused_auto",
    "opencv_explicit",
}

FORMAL_CASE_FIELDS = (
    "input_format",
    "input_shape",
    "output_shape",
    "output_type",
    "layout",
    "geometry",
    "interpolation",
)

FORMAL_SESSION_INVARIANT_FIELDS = (
    "ring_frames",
    "algorithm_path",
    "checksum",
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
    "allocation_mode",
)

SCHEMA_V4_RECIPE_FIELDS = (
    "numeric_contract",
    "oracle_contract",
    "oracle_checksum",
    "oracle_match",
    "recipe_id",
    "recipe_contract_version",
    "recipe_fingerprint",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--cv-limit", type=float, default=0.03)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--label", default="stable performance proof")
    parser.add_argument(
        "--allow-incomplete-metadata",
        action="store_true",
        help="allow historical diagnostic CSVs without complete companion metadata",
    )
    return parser.parse_args()


def geometric_mean(values: Sequence[float]) -> float:
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return (
        sorted_values[lower]
        + (sorted_values[upper] - sorted_values[lower]) * weight
    )


def bootstrap_geomean_ci(
    values: Sequence[float], samples: int, seed: int
) -> Tuple[float, float]:
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        estimates.append(
            geometric_mean([rng.choice(values) for _ in range(len(values))])
        )
    estimates.sort()
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def recompute_row_timing(row: dict) -> None:
    try:
        repeats = int(row.get("repeats", "0"))
    except ValueError as error:
        raise ValueError("invalid repeats in benchmark row") from error
    if repeats <= 0:
        raise ValueError("benchmark row requires positive repeats")
    tokens = row.get("samples_ms", "").split(";")
    if len(tokens) != repeats:
        raise ValueError(
            f"samples_ms count does not match repeats: {len(tokens)} != {repeats}"
        )
    try:
        samples = [float(token) for token in tokens]
    except ValueError as error:
        raise ValueError("samples_ms contains a non-numeric value") from error
    if not all(math.isfinite(value) and value > 0.0 for value in samples):
        raise ValueError("samples_ms must contain finite positive values")
    ordered = sorted(samples)
    mean = sum(samples) / len(samples)
    variance = sum((value - mean) ** 2 for value in samples) / len(samples)
    recomputed = {
        "min_ms": ordered[0],
        "p50_ms": percentile(ordered, 0.50),
        "p90_ms": percentile(ordered, 0.90),
        "p95_ms": percentile(ordered, 0.95),
        "max_ms": ordered[-1],
        "cv": math.sqrt(variance) / mean,
    }
    summary_abs_tolerance = (
        2e-6 if row.get("schema_version") == "4" else 1e-5
    )
    for field, value in recomputed.items():
        try:
            reported = float(row.get(field, "nan"))
        except ValueError as error:
            raise ValueError(f"invalid reported timing field {field}") from error
        if not math.isfinite(reported) or not math.isclose(
            reported, value, rel_tol=5e-6, abs_tol=summary_abs_tolerance
        ):
            raise ValueError(
                f"reported {field} does not match samples_ms: {reported} != {value}"
            )
    row["_timing_p50_ms"] = recomputed["p50_ms"]
    row["_timing_cv"] = recomputed["cv"]
    # Older CSVs and clocks without sufficient resolution have no CPU series.
    # Keep this data separate from the wall-clock gate and confidence interval.
    def read_series(field: str) -> List[float]:
        try:
            series = [float(token) for token in row[field].split(";")]
        except ValueError as error:
            raise ValueError(f"non-numeric {field}") from error
        if len(series) != repeats or not all(math.isfinite(x) and x > 0 for x in series):
            raise ValueError(f"{field} requires one finite positive value per repeat")
        return series

    if row.get("thread_cpu_samples_ms"):
        cpu = read_series("thread_cpu_samples_ms")
        row["_thread_cpu_cv"] = statistics.pstdev(cpu) / statistics.mean(cpu)
    counters = ("process_cpu_samples_ms", "process_cycles_per_frame", "process_instructions_per_frame")
    if any(row.get(key) for key in counters):
        if not all(row.get(key) for key in counters):
            raise ValueError("incomplete process counters")
        cpu, cycles, instructions = map(read_series, counters)
        rate = [c / t / 1e6 for c, t in zip(cycles, cpu)]
        cpi = [c / n for c, n in zip(cycles, instructions)]
        for name, values in (("cycles_per_ns", rate), ("cpi", cpi), ("instructions", instructions)):
            if not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f"invalid process counter ratio {name}")
            row[f"_{name}_cv"] = statistics.pstdev(values) / statistics.mean(values)


def read_sessions(paths: Iterable[Path]) -> Tuple[Dict[RowKey, List[dict]], List[int]]:
    rows: Dict[RowKey, List[dict]] = defaultdict(list)
    sessions = []
    selected_schema = None
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            file_rows = list(csv.DictReader(handle))
        if not file_rows:
            raise ValueError(f"empty session CSV: {path}")
        schema_values = {row.get("schema_version", "") for row in file_rows}
        if len(schema_values) != 1:
            raise ValueError(f"mixed schema versions in {path}: {schema_values}")
        schema = next(iter(schema_values))
        if schema not in {"2", "3", "4"}:
            raise ValueError(f"unsupported pipeline proof schema in {path}: {schema}")
        if selected_schema is None:
            selected_schema = schema
        elif selected_schema != schema:
            raise ValueError(
                f"mixed input schema versions: {selected_schema} and {schema}"
            )
        session_values = {int(row["session"]) for row in file_rows}
        if len(session_values) != 1:
            raise ValueError(f"mixed session ids in {path}: {session_values}")
        session = next(iter(session_values))
        if session in sessions:
            raise ValueError(f"duplicate session id: {session}")
        sessions.append(session)
        for row in file_rows:
            if row["validation"] != "pass":
                raise ValueError(
                    f"validation failure: {path}:{row['case_id']}:"
                    f"{row['cache_mode']}:{row['implementation']}"
                )
            row = dict(row)
            row["_path"] = str(path)
            recompute_row_timing(row)
            rows[(row["case_id"], row["cache_mode"], row["implementation"])].append(row)
    sessions.sort()
    if len(sessions) < 3:
        raise ValueError("at least three independent sessions are required")
    for key, grouped in rows.items():
        if len(grouped) != len(sessions):
            raise ValueError(f"missing session rows for {key}")
        grouped.sort(key=lambda row: int(row["session"]))
    return rows, sessions


def session_value(grouped: Sequence[dict], field: str) -> str:
    values = {
        row.get(field, "not_reported") or "not_reported"
        for row in grouped
    }
    if len(values) == 1:
        return next(iter(values))
    return "mixed:" + "|".join(sorted(values))


def validate_formal_session_invariants(
    rows: Dict[RowKey, List[dict]], sessions: Sequence[int]
) -> Dict[RowKey, Dict[str, str]]:
    expected_sessions = list(sessions)
    required_case_ids = {f"PF{index}" for index in range(1, 7)}
    for case_id in required_case_ids:
        for cache_mode in ("hot", "streaming"):
            observed_implementations = {
                implementation
                for observed_case, observed_cache, implementation in rows
                if observed_case == case_id and observed_cache == cache_mode
            }
            if observed_implementations != FORMAL_IMPLEMENTATIONS:
                raise ValueError(
                    "formal family report requires the exact implementation set for "
                    f"{case_id}/{cache_mode}; observed "
                    f"{sorted(observed_implementations)}"
                )

    for case_id in required_case_ids:
        case_rows = [
            row
            for key, grouped in rows.items()
            if key[0] == case_id
            for row in grouped
        ]
        for field in FORMAL_CASE_FIELDS:
            values = {row.get(field, "") for row in case_rows}
            if "" in values:
                raise ValueError(
                    f"missing formal case field {field} for {case_id}"
                )
            if len(values) != 1:
                raise ValueError(
                    f"mixed formal case field {field} for {case_id}: "
                    f"{sorted(values)}"
                )

    schemas = {
        row.get("schema_version", "")
        for grouped in rows.values()
        for row in grouped
    }
    if len(schemas) != 1:
        raise ValueError(f"mixed formal schemas: {sorted(schemas)}")
    schema = next(iter(schemas))
    invariant_fields = FORMAL_SESSION_INVARIANT_FIELDS
    if schema == "4":
        invariant_fields += SCHEMA_V4_RECIPE_FIELDS

    invariants: Dict[RowKey, Dict[str, str]] = {}
    for key, grouped in sorted(rows.items()):
        grouped_sessions = sorted(int(row["session"]) for row in grouped)
        if grouped_sessions != expected_sessions:
            raise ValueError(
                f"formal session membership mismatch for {key}: "
                f"{grouped_sessions} != {expected_sessions}"
            )
        current: Dict[str, str] = {}
        for field in invariant_fields:
            values = {row.get(field, "") for row in grouped}
            if "" in values:
                raise ValueError(
                    f"missing formal session field {field} for {key}"
                )
            if len(values) != 1:
                raise ValueError(
                    f"mixed formal session field {field} for {key}: "
                    f"{sorted(values)}"
                )
            current[field] = next(iter(values))
        if schema == "4":
            implementation = key[2]
            if current["numeric_contract"] not in {
                "pipeline-normalize-exact-divide",
                "pipeline-normalize-prepared-reciprocal",
            }:
                raise ValueError(
                    f"invalid numeric contract for {key}: "
                    f"{current['numeric_contract']}"
                )
            if current["oracle_contract"] != current["numeric_contract"]:
                raise ValueError(f"oracle/numeric contract mismatch for {key}")
            if current["oracle_checksum"] != current["checksum"]:
                raise ValueError(f"oracle checksum mismatch for {key}")
            expected_oracle_match = (
                "normalize-bitwise" if implementation == "opencv_explicit" else "bitwise"
            )
            if current["oracle_match"] != expected_oracle_match:
                raise ValueError(
                    f"unexpected oracle match for {key}: {current['oracle_match']}"
                )
            if implementation in {"cvh_fused_scalar", "cvh_fused_auto"}:
                if current["recipe_id"] in {"", "not_reported"}:
                    raise ValueError(f"missing Recipe id for {key}")
                if int(current["recipe_contract_version"]) <= 0:
                    raise ValueError(f"invalid Recipe contract version for {key}")
                if int(current["recipe_fingerprint"]) <= 0:
                    raise ValueError(f"invalid Recipe fingerprint for {key}")
            elif any(
                current[field] != expected
                for field, expected in (
                    ("recipe_id", "not_reported"),
                    ("recipe_contract_version", "0"),
                    ("recipe_fingerprint", "0"),
                )
            ):
                raise ValueError(
                    f"non-Recipe implementation reports Recipe identity for {key}"
                )
        invariants[key] = current
    return invariants


def metadata_path_for(csv_path: Path) -> Path:
    if csv_path.suffix == ".csv":
        return csv_path.with_suffix(".meta.json")
    return Path(str(csv_path) + ".meta.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def display_path(value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        return value
    return os.path.relpath(path, Path.cwd())


def read_metadata(paths: Sequence[Path], allow_incomplete: bool) -> List[dict]:
    required_fields = (
        "metadata_schema_version",
        "mode",
        "suite",
        "profile",
        "output_csv",
        "cvh_commit",
        "cvh_dirty",
        "cvh_source_state",
        "opencv_commit",
        "opencv_dirty",
        "opencv_version",
        "opencv_source",
        "opencv_source_state",
        "opencv_build_dir",
        "opencv_build_state",
        "manifest_state",
        "binary_state",
        "cmake_build_type",
        "cmake_options",
        "command",
        "cpu_model",
        "warmup",
        "iters",
        "repeats",
        "threads",
        "session",
        "ring_mib",
        "compiler_id",
        "compiler_version",
        "target_arch",
        "target_os",
        "build_config",
    )
    metadata = []
    for csv_path in paths:
        meta_path = metadata_path_for(csv_path)
        if not meta_path.is_file():
            if allow_incomplete:
                continue
            raise ValueError(f"missing companion metadata: {meta_path}")
        try:
            with meta_path.open(encoding="utf-8") as handle:
                current = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid companion metadata {meta_path}: {error}") from error
        if not isinstance(current, dict):
            raise ValueError(f"metadata root must be an object: {meta_path}")
        if "output_csv" in current and str(current["output_csv"]).lower() != "unknown":
            declared = Path(str(current["output_csv"]))
            if declared.resolve() != csv_path.resolve():
                raise ValueError(
                    f"metadata output_csv mismatch in {meta_path}: "
                    f"{declared} != {csv_path}"
                )
        if "mode" in current and current["mode"] != "opencv_compare":
            raise ValueError(f"unexpected metadata mode in {meta_path}: {current['mode']}")
        if "suite" in current and current["suite"] != "pipeline":
            raise ValueError(f"unexpected metadata suite in {meta_path}: {current['suite']}")
        if allow_incomplete:
            metadata.append(current)
            continue
        incomplete = [
            field
            for field in required_fields
            if field not in current
            or current[field] is None
            or str(current[field]).strip() == ""
            or str(current[field]).strip().lower() == "unknown"
        ]
        if incomplete:
            raise ValueError(
                f"incomplete companion metadata {meta_path}: {', '.join(incomplete)}"
            )
        if current["metadata_schema_version"] != 2:
            raise ValueError(
                f"unsupported metadata schema in {meta_path}: "
                f"{current['metadata_schema_version']}"
            )
        if current["profile"] != "stable:both":
            raise ValueError(
                f"formal family report requires metadata profile stable:both, got "
                f"{current['profile']} in {meta_path}"
            )
        if str(csv_path) not in current["command"]:
            raise ValueError(
                f"metadata command does not name its CSV in {meta_path}"
            )
        for field in ("cvh_commit", "opencv_commit"):
            if re.fullmatch(r"[0-9a-fA-F]{40}", str(current[field])) is None:
                raise ValueError(f"invalid full Git hash for {field} in {meta_path}")
        for field in (
            "cvh_source_state",
            "opencv_source_state",
            "opencv_build_state",
            "manifest_state",
            "binary_state",
        ):
            if re.fullmatch(r"sha256:[0-9a-f]{64}", str(current[field])) is None:
                raise ValueError(f"invalid SHA-256 state for {field} in {meta_path}")
        for field in ("cvh_dirty", "opencv_dirty"):
            if re.fullmatch(r"(?:true|false)(?::\S+)?", str(current[field])) is None:
                raise ValueError(f"invalid dirty declaration for {field} in {meta_path}")
        metadata.append(current)

    identity_fields = (
        "cvh_commit",
        "cvh_dirty",
        "cvh_source_state",
        "opencv_commit",
        "opencv_dirty",
        "opencv_version",
        "opencv_source",
        "opencv_source_state",
        "opencv_build_dir",
        "opencv_build_state",
        "manifest_state",
        "binary_state",
        "cmake_build_type",
        "cmake_options",
        "cpu_model",
        "compiler_id",
        "compiler_version",
        "target_arch",
        "target_os",
        "build_config",
    )
    for field in identity_fields:
        values = {
            str(current[field])
            for current in metadata
            if field in current
            and str(current[field]).strip() != ""
            and str(current[field]).strip().lower() != "unknown"
        }
        if len(values) != 1:
            if len(values) > 1:
                raise ValueError(f"mixed metadata {field} values: {sorted(values)}")
            if not allow_incomplete:
                raise ValueError(f"missing consistent metadata field: {field}")
    return [] if allow_incomplete else metadata


def stable(row: dict, cv_limit: float) -> bool:
    return float(row["_timing_cv"]) <= cv_limit


def format_speedup(value: float) -> str:
    return f"{value:.3f}x"


def write_aggregate_csv(
    path: Path,
    aggregate_rows: Sequence[dict],
    schema: str,
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "evidence_class",
        "metadata_gate",
        "case_id",
        "cache_mode",
        "session_count",
        "stable_sessions",
        "session_speedups_vs_opencv",
        "median_speedup_vs_opencv",
        "geomean_speedup_vs_opencv",
        "ci95_low",
        "ci95_high",
        "min_speedup",
        "max_speedup",
        "candidate_kernel",
        "actual_kernel",
        "candidate_route",
        "actual_route",
        "observed_isa",
        "predicate_gate",
        "reason",
    ]
    if schema == "4":
        insert_at = fieldnames.index("candidate_kernel")
        fieldnames[insert_at:insert_at] = [
            "numeric_contract",
            "recipe_id",
            "recipe_contract_version",
            "recipe_fingerprint",
        ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow({field: row[field] for field in fieldnames})


def main() -> int:
    args = parse_args()
    aggregate_metadata_path = metadata_path_for(args.output_csv)
    if args.output_csv.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_csv}")
    if args.output_md.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_md}")
    if aggregate_metadata_path.exists():
        raise FileExistsError(f"refusing to overwrite {aggregate_metadata_path}")
    rows, sessions = read_sessions(args.inputs)
    metadata = read_metadata(args.inputs, args.allow_incomplete_metadata)
    evidence_class = "diagnostic" if args.allow_incomplete_metadata else "formal"
    metadata_gate = "skipped" if args.allow_incomplete_metadata else "pass"
    input_digests = {str(path): sha256_file(path) for path in args.inputs}
    flat_rows = [row for grouped in rows.values() for row in grouped]
    schema = flat_rows[0]["schema_version"]
    required_case_ids = {f"PF{index}" for index in range(1, 7)}
    observed_case_ids = {case_id for case_id, _, _ in rows}
    if observed_case_ids != required_case_ids:
        raise ValueError(
            "pipeline family report requires exactly PF1-PF6; "
            f"observed {sorted(observed_case_ids)}"
        )
    observed_cache_modes = {cache_mode for _, cache_mode, _ in rows}
    if observed_cache_modes != {"hot", "streaming"}:
        raise ValueError(
            "pipeline family report requires hot and streaming cache modes; "
            f"observed {sorted(observed_cache_modes)}"
        )

    def single_setting(field: str) -> str:
        values = {row.get(field, "") for row in flat_rows}
        if len(values) != 1:
            raise ValueError(f"mixed {field} values: {sorted(values)}")
        return next(iter(values))

    warmup = single_setting("warmup")
    iters = single_setting("iters")
    repeats = single_setting("repeats")
    threads = single_setting("threads")
    profile = single_setting("profile")
    if threads != "1":
        raise ValueError(f"pipeline family report requires threads=1, got {threads}")
    if schema in {"3", "4"}:
        build_config = single_setting("build_config")
        ring_mib = single_setting("ring_mib")
        if build_config.lower() != "release":
            raise ValueError(
                "pipeline family report requires a Release build, got "
                f"{build_config}"
            )
    else:
        build_config = "release (schema v2 frozen method)"
        ring_mib = "64"
    if not args.allow_incomplete_metadata:
        if schema not in {"3", "4"}:
            raise ValueError(
                "formal family report requires pipeline proof schema v3 or v4"
            )
        if profile != "stable":
            raise ValueError(
                f"formal family report requires profile=stable, got {profile}"
            )
        sampling = {
            "warmup": (int(warmup), 20),
            "iters": (int(iters), 50),
            "repeats": (int(repeats), 15),
            "ring_mib": (int(ring_mib), 64),
        }
        for field, (actual, minimum) in sampling.items():
            if actual < minimum:
                raise ValueError(
                    f"formal family report requires {field}>={minimum}, got {actual}"
                )
        if not math.isclose(args.cv_limit, 0.03, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"formal family report requires cv-limit=0.03, got {args.cv_limit}"
            )
        if args.bootstrap_samples < 10000:
            raise ValueError(
                "formal family report requires at least 10000 bootstrap samples"
            )
        if single_setting("mode") != "opencv_compare":
            raise ValueError("formal family report requires mode=opencv_compare")
        if single_setting("suite") != "pipeline":
            raise ValueError("formal family report requires suite=pipeline")
        formal_invariants = validate_formal_session_invariants(rows, sessions)
        if schema == "4":
            metadata_contracts = {
                str(current.get("numeric_contract", "unknown"))
                for current in metadata
            }
            if len(metadata_contracts) != 1 or "unknown" in metadata_contracts:
                raise ValueError(
                    "formal schema-v4 evidence requires one complete "
                    "numeric_contract in companion metadata"
                )
            csv_contracts = {
                identity["numeric_contract"]
                for identity in formal_invariants.values()
            }
            if metadata_contracts != csv_contracts:
                raise ValueError(
                    "metadata/CSV numeric_contract mismatch: "
                    f"{sorted(metadata_contracts)} != {sorted(csv_contracts)}"
                )
    else:
        formal_invariants = {}
    for csv_path, current in zip(args.inputs, metadata):
        for field, csv_value in (
            ("warmup", warmup),
            ("iters", iters),
            ("repeats", repeats),
            ("threads", threads),
        ):
            if str(current[field]) != csv_value:
                raise ValueError(
                    f"metadata/CSV {field} mismatch for {current['output_csv']}: "
                    f"{current[field]} != {csv_value}"
                )
        csv_sessions = {
            int(row["session"])
            for row in flat_rows
            if row["_path"] == str(csv_path)
        }
        expected_session = next(iter(csv_sessions))
        if int(current["session"]) != expected_session:
            raise ValueError(
                f"metadata/CSV session mismatch for {csv_path}: "
                f"{current['session']} != {expected_session}"
            )
        if str(current["ring_mib"]) != ring_mib:
            raise ValueError(
                f"metadata/CSV ring_mib mismatch for {csv_path}: "
                f"{current['ring_mib']} != {ring_mib}"
            )
        if current["implementation"] != (
            "cvh_staged,cvh_fused_scalar,cvh_fused_auto,opencv_explicit"
        ):
            raise ValueError(
                f"unexpected implementation set in metadata for {csv_path}"
            )
        if current["runtime"] != "single_thread":
            raise ValueError(f"unexpected metadata runtime for {csv_path}")
        if current["cmake_build_type"].lower() != "release" or \
                current["build_config"].lower() != "release":
            raise ValueError(
                "formal family report requires Release metadata for "
                f"{current['output_csv']}"
            )
    predicate_keys = sorted(
        {
            (case_id, cache_mode)
            for case_id, cache_mode, implementation in rows
            if implementation == "cvh_fused_auto"
        }
    )

    aggregate_rows = []
    predicate_data = {}
    unstable_rows = []
    for case_id, cache_mode in predicate_keys:
        auto_rows = rows[(case_id, cache_mode, "cvh_fused_auto")]
        opencv_rows = rows[(case_id, cache_mode, "opencv_explicit")]
        staged_rows = rows[(case_id, cache_mode, "cvh_staged")]
        scalar_rows = rows[(case_id, cache_mode, "cvh_fused_scalar")]
        all_implementations = auto_rows + opencv_rows + staged_rows + scalar_rows
        for row in all_implementations:
            if not stable(row, args.cv_limit):
                unstable_rows.append(row)

        speedups = []
        l2_speedups = []
        for auto, opencv, staged in zip(auto_rows, opencv_rows, staged_rows):
            if not (
                auto["session"] == opencv["session"] == staged["session"]
            ):
                raise ValueError(
                    f"session pairing mismatch for {case_id}/{cache_mode}"
                )
            speedup = float(opencv["_timing_p50_ms"]) / float(
                auto["_timing_p50_ms"]
            )
            l2_speedup = float(staged["_timing_p50_ms"]) / float(
                auto["_timing_p50_ms"]
            )
            for field, reported, recomputed in (
                ("speedup_vs_opencv", auto.get("speedup_vs_opencv", "nan"), speedup),
                ("speedup_vs_staged", auto.get("speedup_vs_staged", "nan"), l2_speedup),
            ):
                try:
                    reported_value = float(reported)
                except ValueError as error:
                    raise ValueError(
                        f"invalid {field} for {case_id}/{cache_mode}"
                    ) from error
                if not math.isfinite(reported_value) or not math.isclose(
                    reported_value,
                    recomputed,
                    rel_tol=5e-6,
                    abs_tol=2e-6 if schema == "4" else 5e-5,
                ):
                    raise ValueError(
                        f"reported {field} does not match paired samples for "
                        f"{case_id}/{cache_mode}: {reported_value} != {recomputed}"
                    )
            speedups.append(
                speedup if schema == "4" else float(auto["speedup_vs_opencv"])
            )
            l2_speedups.append(
                l2_speedup if schema == "4" else float(auto["speedup_vs_staged"])
            )
        stable_session_count = sum(
            stable(auto, args.cv_limit) and stable(opencv, args.cv_limit)
            for auto, opencv in zip(auto_rows, opencv_rows)
        )
        median_speedup = statistics.median(speedups)
        geomean_speedup = geometric_mean(speedups)
        ci_low, ci_high = bootstrap_geomean_ci(
            speedups,
            args.bootstrap_samples,
            args.seed + sum(ord(ch) for ch in case_id + cache_mode),
        )
        reasons = []
        if stable_session_count != len(sessions):
            reasons.append("CV gate")
        if median_speedup < 1.20:
            reasons.append("median < 1.20x")
        if ci_low < 1.10:
            reasons.append("CI lower < 1.10x")
        gate = not reasons
        predicate_data[(case_id, cache_mode)] = {
            "speedups": speedups,
            "l2_speedups": l2_speedups,
            "stable_sessions": stable_session_count,
            "gate": gate,
            "reasons": reasons,
            "auto_rows": auto_rows,
        }
        row_key = (case_id, cache_mode, "cvh_fused_auto")
        identity = formal_invariants.get(row_key)
        if identity is None:
            identity = {
                field: session_value(auto_rows, field)
                for field in FORMAL_SESSION_INVARIANT_FIELDS
            }
            for field in SCHEMA_V4_RECIPE_FIELDS:
                identity[field] = session_value(auto_rows, field)
        aggregate_rows.append(
            {
                "evidence_class": evidence_class,
                "metadata_gate": metadata_gate,
                "case_id": case_id,
                "cache_mode": cache_mode,
                "session_count": len(sessions),
                "stable_sessions": stable_session_count,
                "session_speedups_vs_opencv": ";".join(
                    f"{value:.6f}" for value in speedups
                ),
                "median_speedup_vs_opencv": f"{median_speedup:.6f}",
                "geomean_speedup_vs_opencv": f"{geomean_speedup:.6f}",
                "ci95_low": f"{ci_low:.6f}",
                "ci95_high": f"{ci_high:.6f}",
                "min_speedup": f"{min(speedups):.6f}",
                "max_speedup": f"{max(speedups):.6f}",
                "numeric_contract": identity.get(
                    "numeric_contract", "not_reported"
                ),
                "recipe_id": identity.get("recipe_id", "not_reported"),
                "recipe_contract_version": identity.get(
                    "recipe_contract_version", "not_reported"
                ),
                "recipe_fingerprint": identity.get(
                    "recipe_fingerprint", "not_reported"
                ),
                "candidate_kernel": identity["candidate_kernel"],
                "actual_kernel": identity["actual_kernel"],
                "candidate_route": identity["candidate_route"],
                "actual_route": identity["actual_route"],
                "observed_isa": identity["observed_isa"],
                "predicate_gate": "pass" if gate else "fail",
                "reason": "pass" if gate else "; ".join(reasons),
            }
        )

    # The other cache mode may not regress by more than 10% for a public claim.
    for row in aggregate_rows:
        other_mode = "streaming" if row["cache_mode"] == "hot" else "hot"
        other = predicate_data.get((row["case_id"], other_mode))
        if other and statistics.median(other["speedups"]) < 0.90:
            row["predicate_gate"] = "fail"
            suffix = "other cache mode < 0.90x"
            row["reason"] = (
                suffix if row["reason"] == "pass" else row["reason"] + "; " + suffix
            )

    family_rows = []
    for cache_mode in ("hot", "streaming"):
        case_keys = [key for key in predicate_keys if key[1] == cache_mode]
        session_family = []
        session_l2_family = []
        for session_index in range(len(sessions)):
            session_family.append(
                geometric_mean(
                    [
                        predicate_data[key]["speedups"][session_index]
                        for key in case_keys
                    ]
                )
            )
            session_l2_family.append(
                geometric_mean(
                    [
                        predicate_data[key]["l2_speedups"][session_index]
                        for key in case_keys
                    ]
                )
            )
        stable_family = all(
            predicate_data[key]["stable_sessions"] == len(sessions)
            for key in case_keys
        )
        no_regression = all(
            statistics.median(predicate_data[key]["speedups"]) >= 0.95
            for key in case_keys
        )
        family_rows.append(
            (
                cache_mode,
                geometric_mean(session_family),
                min(session_family),
                max(session_family),
                geometric_mean(session_l2_family),
                stable_family,
                no_regression,
            )
        )

    write_aggregate_csv(args.output_csv, aggregate_rows, schema)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)

    fused_rows = [
        row
        for key in predicate_keys
        for row in predicate_data[key]["auto_rows"]
    ]
    structure_ok = all(
        row["execution_groups"] == "1"
        and row["full_frame_intermediates"] == "0"
        and row["allocations_per_run"] == "0"
        and row["workspace_bytes"] == "0"
        for row in fused_rows
    )
    temporary_bytes = [
        int(row["explicit_temporary_bytes"])
        for key in predicate_keys
        for row in rows[(key[0], key[1], "opencv_explicit")]
    ]

    with args.output_md.open("w", encoding="utf-8") as output:
        output.write(f"# cvh Pipeline {args.label}\n\n")
        output.write(
            f"Evidence class: **{evidence_class}**; metadata gate: "
            f"**{metadata_gate}**.\n\n"
        )
        output.write(
            "Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.\n\n"
        )
        output.write("## Method\n\n")
        output.write(
            f"- Sessions: {', '.join(str(value) for value in sessions)}; "
            f"threads {threads}; {build_config}; warmup {warmup}; "
            f"{iters} frames/sample; {repeats} samples.\n"
        )
        output.write(
            "- Cache modes: hot and a "
            f"{ring_mib} MiB input/output ring streaming mode.\n"
        )
        output.write(
            "- Each CSV passed the independent scalar-oracle validation before timing.\n"
        )
        output.write(
            f"- Stability gate: CV <= {args.cv_limit:.0%}; "
            f"{len(unstable_rows)} of {len(predicate_keys) * len(sessions) * 4} "
            "implementation rows exceeded it.\n"
        )
        cpu_rows = [row for group in rows.values() for row in group if "_thread_cpu_cv" in row]
        if cpu_rows:
            high = [row for row in unstable_rows if "_thread_cpu_cv" in row]
            steady_cpu = sum(row["_thread_cpu_cv"] <= args.cv_limit for row in high)
            output.write(
                f"- Thread CPU time was recorded for {len(cpu_rows)} implementation rows. "
                f"Of {len(high)} with high elapsed-time CV, {steady_cpu} had thread CPU "
                f"CV at or below {args.cv_limit:.0%}. Only elapsed time for fused Auto "
                "and OpenCV determines each session's stability.\n"
            )
        counted = [row for row in unstable_rows if "_cycles_per_ns_cv" in row]
        if counted:
            def high_cv(key: str) -> int:
                return sum(row[key] > args.cv_limit for row in counted)

            output.write(
                f"- Process counters covered {len(counted)} unstable rows. "
                f"CV exceeded {args.cv_limit:.0%} for instructions per frame in "
                f"{high_cv('_instructions_cv')} rows, cycles per instruction in "
                f"{high_cv('_cpi_cv')} and cycles per CPU nanosecond in "
                f"{high_cv('_cycles_per_ns_cv')}. Counts can overlap. These process-wide "
                "measurements include helper threads and do not affect the stability decision.\n"
            )
        if metadata:
            source = metadata[0]
            output.write(
                "- Metadata gate: pass; declarations are complete and consistent "
                "across source, toolchain, OpenCV build and CMake identity.\n"
            )
        else:
            output.write(
                "- Metadata gate: skipped by --allow-incomplete-metadata; this "
                "report is diagnostic only.\n"
            )
        output.write("- Inputs:\n")
        for path in args.inputs:
            output.write(f"  - `{path}`; `{input_digests[str(path)]}`\n")

        if metadata:
            source = metadata[0]
            opencv_source_display = display_path(source["opencv_source"])
            opencv_build_display = display_path(source["opencv_build_dir"])
            cmake_display = source["cmake_options"].replace(
                source["opencv_build_dir"], opencv_build_display
            ).replace(source["opencv_source"], opencv_source_display)
            output.write("\n## Source and build identity\n\n")
            output.write(
                f"- cvh: `{source['cvh_commit']}`; dirty=`{source['cvh_dirty']}`; "
                f"source state `{source['cvh_source_state']}`.\n"
            )
            output.write(
                f"- OpenCV: `{source['opencv_commit']}`; "
                f"dirty=`{source['opencv_dirty']}`; source "
                f"`{opencv_source_display}` ({source['opencv_source_state']}); "
                f"build `{opencv_build_display}` "
                f"({source['opencv_build_state']}); version "
                f"`{source['opencv_version']}`.\n"
            )
            output.write(
                f"- Host: `{source['cpu_model']}`, `{source['target_os']}/"
                f"{source['target_arch']}`; compiler `{source['compiler_id']} "
                f"{source['compiler_version']}`.\n"
            )
            output.write(f"- CMake: `{cmake_display}`.\n")
            output.write(
                f"- Manifest: `{source['manifest_state']}`; benchmark binary: "
                f"`{source['binary_state']}`.\n"
            )
            output.write("- Commands:\n")
            for current in metadata:
                output.write(f"  - `{current['command']}`\n")
            output.write(
                "- Markdown paths are repository-relative for portability; exact "
                "absolute paths remain in the raw session metadata.\n"
            )

        output.write("\n## Predicate results\n\n")
        output.write(
            "| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | "
            "Stable sessions | Kernel | Route/ISA | Gate |\n"
        )
        output.write(
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |\n"
        )
        for row in aggregate_rows:
            speeds = ", ".join(
                format_speedup(float(value))
                for value in row["session_speedups_vs_opencv"].split(";")
            )
            output.write(
                f"| {row['case_id']} | {row['cache_mode']} | {speeds} | "
                f"{format_speedup(float(row['geomean_speedup_vs_opencv']))} | "
                f"[{format_speedup(float(row['ci95_low']))}, "
                f"{format_speedup(float(row['ci95_high']))}] | "
                f"{row['stable_sessions']}/{row['session_count']} | "
                f"{row['actual_kernel']} | "
                f"{row['actual_route']}/{row['observed_isa']} | "
                f"{row['predicate_gate']}: {row['reason']} |\n"
            )

        output.write("\n## Family result\n\n")
        output.write(
            "| Cache | PF1-PF6 vs OpenCV geomean | Session range | "
            "Fused vs staged geomean | Stable | No case < 0.95x | Gate |\n"
        )
        output.write("| --- | ---: | ---: | ---: | --- | --- | --- |\n")
        family_results = []
        for (
            mode,
            geomean_value,
            minimum,
            maximum,
            l2_geomean,
            stable_value,
            no_regression,
        ) in family_rows:
            gate = geomean_value >= 1.20 and stable_value and no_regression
            family_results.append(f"{mode} {'passed' if gate else 'failed'}")
            output.write(
                f"| {mode} | {format_speedup(geomean_value)} | "
                f"{format_speedup(minimum)}–{format_speedup(maximum)} | "
                f"{format_speedup(l2_geomean)} | "
                f"{'yes' if stable_value else 'no'} | "
                f"{'yes' if no_regression else 'no'} | "
                f"{'pass' if gate else 'fail'} |\n"
            )

        output.write("\n## Structural evidence\n\n")
        output.write(
            f"- The L1 fused structure check {'passed' if structure_ok else 'failed'}. "
            "It requires one execution group, zero full-frame intermediates, zero "
            "workspace bytes and zero planned allocations per run for every fused Auto row.\n"
        )
        output.write(
            "- OpenCV explicit temporary storage range: "
            f"{min(temporary_bytes):,}–{max(temporary_bytes):,} bytes, excluding "
            "caller-owned output.\n"
        )

        output.write("\n## Decision\n\n")
        output.write(
            f"- In the PF1-PF6 family comparison with OpenCV, {' and '.join(family_results)}. "
            "The fused versus staged column measures the separate L2 comparison.\n"
        )
        passing_predicates = [
            row
            for row in aggregate_rows
            if row["predicate_gate"] == "pass"
        ]
        if evidence_class != "formal":
            output.write("- Results are diagnostic only because metadata checks were skipped.\n")
        elif passing_predicates:
            labels = ", ".join(
                f"{row['case_id']} {row['cache_mode']} "
                f"({format_speedup(float(row['geomean_speedup_vs_opencv']))}, "
                f"CI lower {format_speedup(float(row['ci95_low']))})"
                for row in passing_predicates
            )
            output.write(
                f"- The individual gates passed on this device for {labels}.\n"
            )
        else:
            output.write(
                "- No exact predicate passes every frozen speed, confidence, and "
                "stability gate.\n"
            )
        output.write("- An edge-device claim requires measurements on two ARM Linux devices.\n")

    aggregate_metadata = {
        "metadata_schema_version": 1,
        "evidence_class": evidence_class,
        "metadata_gate": metadata_gate,
        "output_csv": str(args.output_csv),
        "output_csv_sha256": sha256_file(args.output_csv),
        "output_md": str(args.output_md),
        "output_md_sha256": sha256_file(args.output_md),
        "inputs": [
            {
                "csv": str(path),
                "csv_sha256": input_digests[str(path)],
                "metadata": str(metadata_path_for(path)),
                "metadata_sha256": (
                    sha256_file(metadata_path_for(path))
                    if metadata_path_for(path).is_file()
                    else "missing"
                ),
            }
            for path in args.inputs
        ],
        "cv_limit": args.cv_limit,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "label": args.label,
    }
    with aggregate_metadata_path.open("x", encoding="utf-8") as output:
        json.dump(aggregate_metadata, output, indent=2, sort_keys=True)
        output.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
