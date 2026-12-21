#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Iterable, List, Tuple


EXPECTED_SCHEMA_VERSION = "2"
SAMPLING = ("threads", "warmup", "iters", "repeats")
INPUT_SIZE = ("pixels", "elements")
CASE_FIELDS = ("suite", "module", "op", "variant", "depth", "channels", "layout", "shape")
DIMENSIONS = ("src_width", "src_height", "dst_width", "dst_height", "width", "height")


def read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def row_metric_ms(row: dict) -> float:
    for key in ("median_ms", "median_ms_per_call", "ms_per_iter", "cvh_ms"):
        value = row.get(key, "")
        if value not in ("", None):
            try:
                return float(value)
            except ValueError:
                continue
    return 0.0


def row_key(row: dict) -> Tuple[str, ...]:
    return tuple(str(row.get(k, "")) for k in (*CASE_FIELDS, *DIMENSIONS, "allocation_mode"))


def short_case(row: dict) -> str:
    parts = []
    for key in ("suite", "op", "variant", "depth", "channels", "layout", "shape", "backend", "entry", "allocation_mode"):
        value = row.get(key, "")
        if value:
            parts.append(f"{key}={value}")
    return ", ".join(parts) if parts else str(row_key(row))


def geomean(values: Iterable[float]) -> float:
    vals = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not vals:
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def decimal_value(raw: str) -> Decimal:
    # The legacy calculation also needs a finite, representable binary float.
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", raw):
        raise ValueError(f"invalid decimal {raw!r}")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        raise ValueError(f"invalid decimal {raw!r}") from None
    approx = float(value)
    if not math.isfinite(approx) or (value and not approx):
        raise ValueError(f"out of range decimal {raw!r}")
    return value


def slowdown_limit(raw: str) -> Decimal:
    value = decimal_value(raw)
    if value < 0:
        raise ValueError("negative slowdown limit")
    return value


def internal_rows(path: Path, suite: str, errors: list, policy: dict) -> dict:
    module = {"core_mat": "core", "imgproc": "imgproc"}.get(suite)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: empty or duplicate CSV header")
        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            if row.get("schema_version") != EXPECTED_SCHEMA_VERSION:
                raise ValueError(f"{path}:{reader.line_num}: incompatible benchmark schema")
            if row.get("implementation") in ("scalar_fallback", "opencv_ui_fastpath"):
                continue
            if (row.get("implementation") != "cvh_headers" or row.get("mode") != "internal"
                    or row.get("suite") != suite or (module and row.get("module") != module)):
                raise ValueError(f"{path}:{reader.line_num}: unexpected implementation, mode, suite or module")
            key = row_key(row)
            if key in rows:
                raise ValueError(f"{path}:{reader.line_num}: duplicate canonical case {short_case(row)}")
            rows[key] = row
            missing = [k for k in (*CASE_FIELDS, "allocation_mode", "status") if not row.get(k, "").strip()]
            if missing:
                raise ValueError(f"{path}:{reader.line_num}: missing {', '.join(missing)}")
            if row["status"] == "UNSUPPORTED":
                continue
            if row["status"] != "OK":
                errors.append(f"{path.name}: {short_case(row)} status={row['status']!r}")
                continue
            for field in (*SAMPLING, *INPUT_SIZE, "checksum"):
                raw = row.get(field, "")
                if (not raw.isascii() or not raw.isdecimal()
                        or (field not in ("warmup", "checksum") and not raw.strip("0"))):
                    errors.append(f"{path.name}: {short_case(row)} invalid {field}={raw!r}")
            if not row.get("dispatch_path", "").strip():
                errors.append(f"{path.name}: {short_case(row)} missing dispatch_path")
            if policy and any(row.get(k) != v for k, v in policy["sampling"].items()):
                errors.append(f"{path.name}: {short_case(row)} unexpected P8 sampling")
    if not rows:
        raise ValueError(f"{path}: no cvh_headers rows")
    if policy:
        # Include excluded cases and the support boundary, independent of CSV ordering.
        inventory = sorted((k, r["status"], r.get("pixels"), r.get("elements")) for k, r in rows.items())
        digest = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
        if digest != policy["inventory_sha256"].get(suite):
            errors.append(f"{path.name}: P8 inventory mismatch sha256={digest}")
    return rows


def check_pair(left: dict, right: dict, label: str, fields: tuple, errors: list) -> None:
    for key in sorted(left.keys() ^ right.keys()):
        row = left.get(key) or right[key]
        errors.append(f"{label}: {'missing' if key in left else 'added'} {short_case(row)}")
    for key in sorted(left.keys() & right.keys()):
        a, b = left[key], right[key]
        for field in fields:
            if a.get(field) != b.get(field):
                errors.append(f"{label}: {short_case(a)} {field} {a.get(field)!r} -> {b.get(field)!r}")


def write_internal(args: argparse.Namespace, summary: dict) -> None:
    if args.output_md:
        validation, exact = summary["validation"], summary["exact"]
        lines = [
            f"# Internal Benchmark Regression: {args.suite}", "",
            f"- Baseline CSV: `{args.baseline}`",
            f"- Current CSV: `{args.current}`",
            f"- Revisions: `{summary['revisions'][0]}` → `{summary['revisions'][1]}`",
            f"- Data: `{validation['status']}`",
            f"- Checksum changes requiring review: `{len(validation['checksum_changes'])}`",
            f"- Gate exit code: `{summary['exit_code']}`",
            f"- Schema version: `{summary['schema_version']}`",
            f"- Max slowdown gate: `{summary['max_slowdown']:.2%}`",
            f"- Missing cases: `{summary['missing']}`",
            f"- Added cases: `{summary['added']}`",
            f"- Legacy failures / compared: `{summary['failures']} / {summary['compared']}`",
            f"- Legacy exit code: `{summary['legacy_exit_code']}`",
            f"- Exact failures / timed pairs (diagnostic): `{exact['failures']} / {exact['compared']}`",
            f"- Geomean speedup: `{summary['geomean_speedup']:.4f}`",
        ]
        if args.suite == "imgproc":
            lines.extend([
                "",
                "The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute "
                "a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.",
            ])
        if validation["errors"]:
            lines.extend(["", "## Invalid Evidence", ""])
            lines.extend(f"- {error}" for error in validation["errors"])
        for title, items in (("Checksum Changes", validation["checksum_changes"]),
                             ("Dispatch Changes", validation["dispatch_changes"])):
            if items:
                lines.extend(["", "## " + title, "", markdown_table(["Case", "Baseline", "Current"],
                              [[r["case"], r["baseline"], r["current"]] for r in items])])
        if exact["differences"]:
            lines.extend(["", "## Boundary Differences", "", markdown_table(
                ["Case", "Baseline ms", "Current ms", "Legacy failed", "Exact failed"],
                [[r["case"], r["baseline_ms"], r["current_ms"], str(r["legacy_failed"]),
                  str(r["exact_failed"])] for r in exact["differences"]])])
        if summary["top_regressions"]:
            lines.extend(["", "## Top Regressions", "", markdown_table(
                ["Case", "Baseline ms", "Current ms", "Speedup", "Slowdown"],
                [[r["case"], f"{r['baseline_ms']:.6f}", f"{r['current_ms']:.6f}",
                  f"{r['speedup']:.4f}", f"{r['slowdown']:.2%}"] for r in summary["top_regressions"]])])
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def compare_internal(args: argparse.Namespace) -> int:
    limit = slowdown_limit(str(args.max_slowdown))
    factor = 1 + Fraction(limit)
    revisions = getattr(args, "revisions", ("unknown", "unknown"))
    errors, checksums, dispatch = [], [], []
    validation = {
        "status": "invalid", "errors": errors, "checksum_changes": checksums, "dispatch_changes": dispatch,
        "p8_stable": getattr(args, "p8_stable", False),
        "reference_prefix": str(getattr(args, "reference_prefix", None) or ""),
    }
    exact = {"version": 1, "max_slowdown": str(limit), "compared": 0, "failures": 0, "differences": []}
    summary = {
        "mode": "internal_regression", "suite": args.suite, "schema_version": EXPECTED_SCHEMA_VERSION,
        "baseline": str(args.baseline), "current": str(args.current), "revisions": revisions,
        "max_slowdown": float(limit), "compared": 0, "failures": 0, "missing": 0, "added": 0,
        "geomean_speedup": 0.0, "top_regressions": [], "legacy_exit_code": 2, "exit_code": 2,
        "validation": validation, "exact": exact,
    }
    policy = {}
    if validation["p8_stable"]:
        config = json.loads((Path(__file__).resolve().parents[1] / "gate_policy.json").read_text())
        policy = config["benchmark_framework"]["modes"]["internal_regression"]["p8_stable"]
        if limit != Decimal("0.08"):
            errors.append("P8 stable requires max_slowdown=0.08")
    try:
        left = internal_rows(Path(args.baseline), args.suite, errors, policy)
        right = internal_rows(Path(args.current), args.suite, errors, policy)
        fields = ("status", *SAMPLING, *INPUT_SIZE)
        check_pair(left, right, "baseline/current", fields, errors)
        if validation["reference_prefix"]:
            for side, rows in (("baseline", left), ("current", right)):
                path = Path(f"{validation['reference_prefix']}_{side}.csv")
                first = internal_rows(path, args.suite, errors, policy)
                check_pair(first, rows, f"{side} vs first session", (*fields, "checksum", "dispatch_path"), errors)
    except (ValueError, csv.Error, OSError) as exc:
        summary["schema_error"] = str(exc)
        errors.append(str(exc))
        write_internal(args, summary)
        print(f"benchmark_report: internal schema_error={exc}", file=sys.stderr)
        return 2

    baseline = {k: r for k, r in left.items() if r["status"] == "OK"}
    current = {k: r for k, r in right.items() if r["status"] == "OK"}
    missing = [short_case(r) for k, r in baseline.items() if k not in current]
    added = [short_case(r) for k, r in current.items() if k not in baseline]
    comparisons = []
    for key, base in baseline.items():
        if key not in current:
            continue
        cur = current[key]
        summary["compared"] += 1
        case = short_case(base)
        for field, changes in (("checksum", checksums), ("dispatch_path", dispatch)):
            if base.get(field) != cur.get(field):
                changes.append({"case": case, "key": key, "baseline": base.get(field, ""),
                                "current": cur.get(field, "")})
                if revisions[0] != "unknown" and revisions[0] == revisions[1]:
                    errors.append(f"{case} same revision changed {field}")

        a, b = base.get("median_ms", ""), cur.get("median_ms", "")
        try:
            ams, bms = decimal_value(a), decimal_value(b)
            if ams <= 0 or bms <= 0:
                raise ValueError
            base_ms, cur_ms = float(ams), float(bms)
            speedup, slowdown = base_ms / cur_ms, cur_ms / base_ms - 1.0
            if not math.isfinite(speedup) or not math.isfinite(slowdown):
                raise ValueError
        except ValueError:
            errors.append(f"{case} invalid median_ms pair {a!r} -> {b!r}")
            continue

        # Preserve the historical binary-float expression, including its boundary behavior.
        legacy_failed = slowdown > summary["max_slowdown"]
        exact_failed = Fraction(bms) > factor * Fraction(ams)
        summary["failures"] += int(legacy_failed)
        exact["compared"] += 1
        exact["failures"] += int(exact_failed)
        if legacy_failed != exact_failed:
            exact["differences"].append({"case": case, "key": key, "baseline_ms": a, "current_ms": b,
                                         "legacy_failed": legacy_failed, "exact_failed": exact_failed})
        comparisons.append({
            "case": case, "baseline_ms": base_ms, "current_ms": cur_ms,
            "speedup": speedup, "slowdown": slowdown,
            "baseline_dispatch": base.get("dispatch_path", ""), "current_dispatch": cur.get("dispatch_path", ""),
        })

    if not summary["compared"]:
        errors.append("no common supported cvh_headers cases")
    comparisons.sort(key=lambda item: item["slowdown"], reverse=True)
    speedups = [item["speedup"] for item in comparisons]
    validation["status"] = "invalid" if errors else "valid"
    legacy = int(bool(summary["failures"] or missing))
    summary.update(
        missing=len(missing), added=len(added), missing_cases=missing[:50], added_cases=added[:50],
        geomean_speedup=geomean(speedups), min_speedup=min(speedups, default=0.0),
        max_speedup=max(speedups, default=0.0), top_regressions=comparisons[:20], legacy_exit_code=legacy,
        exit_code=2 if not summary["compared"] else int(bool(legacy or errors or checksums)),
    )
    write_internal(args, summary)
    print(
        "benchmark_report: internal "
        f"suite={args.suite} compared={summary['compared']} missing={summary['missing']} added={summary['added']} "
        f"failures={summary['failures']} geomean_speedup={summary['geomean_speedup']:.4f} "
        f"legacy={legacy} exact={exact['failures']}/{exact['compared']} differences={len(exact['differences'])} "
        f"data={validation['status']} errors={len(errors)} checksum_review={len(checksums)} gate={summary['exit_code']}"
    )
    return summary["exit_code"]


def render_opencv_compare(args: argparse.Namespace) -> int:
    rows = read_csv(Path(args.compare))
    supported = [row for row in rows if row.get("status", "OK") == "OK"]
    speedups = []
    for row in supported:
        try:
            speedups.append(float(row.get("speedup", "0") or "0"))
        except ValueError:
            pass
    summary = {
        "mode": "opencv_compare",
        "suite": args.suite,
        "compare": args.compare,
        "rows": len(rows),
        "supported": len(supported),
        "unsupported": len(rows) - len(supported),
        "geomean_opencv_over_cvh": geomean(speedups),
    }
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# OpenCV Compare: {args.suite}",
            "",
            f"- Compare CSV: `{args.compare}`",
            f"- Rows: `{summary['rows']}`",
            f"- Supported: `{summary['supported']}`",
            f"- Unsupported: `{summary['unsupported']}`",
            f"- Geomean `OpenCV/CVH`: `{summary['geomean_opencv_over_cvh']:.4f}`",
            "",
        ]
        out_md.write_text("\n".join(lines), encoding="utf-8")
    print(
        "benchmark_report: opencv_compare "
        f"suite={args.suite} rows={summary['rows']} supported={summary['supported']} "
        f"geomean={summary['geomean_opencv_over_cvh']:.4f}"
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render benchmark reports and enforce internal regression gates.")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_internal = sub.add_parser("internal", help="Compare baseline/current CSV files.")
    p_internal.add_argument("--suite", required=True)
    p_internal.add_argument("--baseline", required=True)
    p_internal.add_argument("--current", required=True)
    p_internal.add_argument("--output-md", default="")
    p_internal.add_argument("--output-json", default="")
    p_internal.add_argument("--max-slowdown", type=slowdown_limit, default="0.08")
    p_internal.add_argument("--p8-stable", action="store_true", help="Require the frozen P8 inventory and sampling.")
    p_internal.add_argument("--revisions", nargs=2, metavar=("BASELINE", "CURRENT"), default=("unknown", "unknown"))
    p_internal.add_argument("--reference-prefix", help="First session CSV prefix for same-side drift checks.")

    p_opencv = sub.add_parser("opencv-compare", help="Render an OpenCV compare CSV.")
    p_opencv.add_argument("--suite", required=True)
    p_opencv.add_argument("--compare", required=True)
    p_opencv.add_argument("--output-md", default="")
    p_opencv.add_argument("--output-json", default="")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "internal":
        try:
            return compare_internal(args)
        except (OSError, ValueError) as exc:
            print(f"benchmark_report: {exc}", file=sys.stderr)
            return 2
    if args.mode == "opencv-compare":
        return render_opencv_compare(args)
    raise SystemExit(f"unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
