#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Iterable, List, Tuple


EXPECTED_SCHEMA_VERSION = "2"


def read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


CASE_FIELDS = ("suite", "module", "op", "variant", "depth", "channels", "layout", "shape")
DIMENSIONS = ("src_width", "src_height", "dst_width", "dst_height", "width", "height")


def row_key(row: dict) -> Tuple[str, ...]:
    return tuple(row.get(k, "") for k in (*CASE_FIELDS, *DIMENSIONS, "allocation_mode"))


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


SAMPLING = ("threads", "warmup", "iters", "repeats", "pixels", "elements")


def internal_rows(path: str, suite: str) -> dict:
    module = {"core_mat": "core", "imgproc": "imgproc"}.get(suite)
    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path} has an empty or duplicate header")
        for r in reader:
            if None in r or None in r.values() or r.get("schema_version") != EXPECTED_SCHEMA_VERSION:
                raise ValueError(f"{path} row {reader.line_num} has an incompatible schema")
            if r.get("implementation") in ("scalar_fallback", "opencv_ui_fastpath"):
                continue
            if (r.get("implementation") != "cvh_headers" or r.get("mode") != "internal"
                    or r.get("suite") != suite or (module and r.get("module") != module)):
                raise ValueError(f"{path} row {reader.line_num} has unexpected provenance")
            if not all(r.get(k, "").strip() for k in (*CASE_FIELDS, "allocation_mode", "status")):
                raise ValueError(f"{path} row {reader.line_num} has incomplete identity")
            key = row_key(r)
            if key in rows:
                raise ValueError(f"{path} duplicate case {short_case(r)}")
            rows[key] = r
    return rows


def validate_stable(rows: dict, suite: str, policy: dict, path: str, errors: list) -> None:
    # Reuse the P8 identity digest, including explicitly unsupported cases.
    inventory = sorted((k, r["status"], r.get("pixels"), r.get("elements")) for k, r in rows.items())
    digest = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
    if digest != policy["inventory_sha256"].get(suite):
        errors.append(f"{path} stable inventory mismatch {digest}")
    for r in rows.values():
        if r["status"] != "OK":
            continue
        for field, expected in policy["sampling"].items():
            # The earlier CSVs use 20. Never compare different batch sizes.
            if field == "iters" and r["op"] == "IS_CONTOUR_CONVEX" and r.get(field) == "4096":
                continue
            if r.get(field) != expected:
                errors.append(f"{path} stable sampling mismatch in {field}")
                return


def check_pair(base, cur, references):
    mismatches = []
    for name in (*SAMPLING, "checksum"):
        value = base.get(name, "")
        if (not value.isascii() or not value.isdecimal()
                or (name not in ("warmup", "checksum") and not value.strip("0"))
                or value != cur.get(name) or value != references[0].get(name)):
            mismatches.append(name)
    for row, ref in zip((base, cur), references):
        if (ref.get("status") != "OK" or not row.get("dispatch_path", "").strip()
                or row["dispatch_path"] != ref.get("dispatch_path")):
            mismatches.append("status/dispatch")
    if mismatches:
        raise ValueError("invalid or changed " + ", ".join(mismatches))
    try:
        old, new = (Decimal(r["median_ms"]) for r in (base, cur))
        if not all(0 < float(t) < math.inf for t in (old, new)):
            raise ValueError
        ratio = Fraction(new) / Fraction(old)
        if not all(math.isfinite(float(x)) for x in (ratio, 1 / ratio)):
            raise ValueError
    except (InvalidOperation, ValueError, OverflowError, KeyError):
        raise ValueError(f"invalid median_ms {base.get('median_ms')} / {cur.get('median_ms')}") from None
    return float(old), float(new), ratio


def compare_internal(args: argparse.Namespace) -> int:
    errors, comparisons, pairs = [], [], []
    missing, added, dispatch = [], [], []
    by_case = defaultdict(list)
    references = {}
    summary = {
        "mode": "internal_regression", "suite": args.suite, "schema_version": EXPECTED_SCHEMA_VERSION,
        "baseline": args.baseline[0], "current": args.current[0], "pairs": pairs,
        "errors": errors, "dispatch_changes": dispatch, "control": args.control, "stable": args.stable,
    }
    try:
        limit = Decimal(args.max_slowdown)
        if not limit.is_finite() or not math.isfinite(float(limit)) or limit < 0 or (limit and not float(limit)):
            raise ValueError("invalid slowdown limit")
        summary["max_slowdown"] = float(limit)
        policy = None
        if args.stable:
            config = Path(__file__).resolve().parents[1] / "gate_policy.json"
            modes = json.loads(config.read_text(encoding="utf-8"))["benchmark_framework"]["modes"]
            policy = modes["internal_regression"]["stable"]
            if len(args.baseline) < 3 or limit > Decimal(policy["max_slowdown"]):
                errors.append("stable requires at least three pairs and a limit no higher than 8%")
        factor = 1 + Fraction(limit)
        if len(args.baseline) != len(args.current):
            raise ValueError("unpaired input CSVs")
        paths = args.baseline + args.current
        if len({Path(p).resolve() for p in paths}) != len(paths):
            raise ValueError("reused session input")
        seen = set()
        for i, (a, b) in enumerate(zip(args.baseline, args.current), 1):
            left, right = internal_rows(a, args.suite), internal_rows(b, args.suite)
            if policy:
                for rows, path in ((left, a), (right, b)):
                    validate_stable(rows, args.suite, policy, path, errors)
                    # A control uses one executable but still needs independent trials.
                    signature = tuple(sorted((k, r.get("median_ms"), r.get("min_ms")) for k, r in rows.items()))
                    if signature in seen:
                        errors.append(f"{path} reused session measurements")
                    seen.add(signature)
            pair = {"baseline": a, "current": b, "compared": 0, "failures": 0}
            pairs.append(pair)
            missing.extend(short_case(left[k]) for k in sorted(left.keys() - right.keys()))
            added.extend(short_case(right[k]) for k in sorted(right.keys() - left.keys()))
            if left.keys() != right.keys():
                errors.append(f"pair {i} has different inventories")
            for side, rows in (("baseline", left), ("current", right)):
                ref = references.setdefault(side, rows)
                if rows.keys() != ref.keys():
                    errors.append(f"pair {i} {side} inventory changed")
            for key, base in left.items():
                if key not in right:
                    continue
                cur = right[key]
                case = short_case(base)
                label = f"pair {i} {case}"
                if base["status"] == cur["status"] == "UNSUPPORTED":
                    if any(ref.get(key, {}).get("status") != "UNSUPPORTED" for ref in references.values()):
                        errors.append(f"{label} support changed")
                    continue
                if base["status"] != "OK" or cur["status"] != "OK":
                    errors.append(f"{label} status {base['status']} / {cur['status']}")
                    continue
                try:
                    old, new, ratio = check_pair(base, cur, [r.get(key, {}) for r in references.values()])
                except ValueError as exc:
                    errors.append(f"{label} {exc}")
                    continue
                if base["dispatch_path"] != cur["dispatch_path"]:
                    dispatch.append({"pair": i, "case": case, "from": base["dispatch_path"],
                                     "to": cur["dispatch_path"]})
                    if args.control:
                        errors.append(f"{label} control dispatch changed")
                item = {"case": case, "pair": i, "baseline_ms": old, "current_ms": new,
                        "speedup": float(1 / ratio), "slowdown": float(ratio - 1),
                        "baseline_dispatch": base["dispatch_path"], "current_dispatch": cur["dispatch_path"]}
                comparisons.append(item)
                by_case[key].append((i, ratio, case))
                pair["compared"] += 1
                pair["failures"] += int(ratio > factor)
            if not pair["compared"]:
                errors.append(f"pair {i} has no valid product comparisons")
    except (OSError, csv.Error, InvalidOperation, ValueError) as exc:
        summary["schema_error"] = str(exc)
        errors.append(str(exc))

    alerts = []
    for samples in by_case.values():
        misses = [i for i, ratio, _ in samples if ratio > factor]
        if not misses:
            continue
        ratios = [ratio for _, ratio, _ in samples]
        alerts.append({"case": samples[0][2], "failed_pairs": misses, "valid_pairs": len(samples),
                       "median_ratio": float(statistics.median(ratios)),
                       "repeated": len(misses) == len(args.baseline) and len(misses) >= 3})
    alerts.sort(key=lambda r: (len(r["failed_pairs"]), r["median_ratio"]), reverse=True)
    comparisons.sort(key=lambda r: r["slowdown"], reverse=True)
    speeds = [item["speedup"] for item in comparisons]
    failures = sum(pair["failures"] for pair in pairs)
    code = 2 if errors else int(bool(failures))
    summary.update(compared=len(comparisons), missing=len(missing), added=len(added), failures=failures,
                   missing_cases=missing, added_cases=added, geomean_speedup=geomean(speeds),
                   min_speedup=min(speeds, default=0), max_speedup=max(speeds, default=0),
                   top_regressions=comparisons[:20], alerts=alerts, repeated=sum(r["repeated"] for r in alerts),
                   exit_code=code)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if args.output_md:
        path = Path(args.output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        breach = "Control noise" if args.control else "Limit exceeded"
        verdict = ("Pass", breach, "Invalid evidence")[code]
        lines = [f"# Internal comparison · {args.suite}", "", f"**{verdict}**", "",
                 f"{failures} of {len(comparisons)} valid comparisons exceeded the "
                 f"{summary.get('max_slowdown', 0):.2%} limit. {len(errors)} validation errors.",
                 f"{summary['repeated']} cases exceeded the limit in every pair (minimum three). "
                 "Each individual miss still blocks acceptance.",
                 "Same binary on both sides. Repeat on a quieter host." if args.control else
                 "Repetition identifies cases for investigation. Check a same-binary control before attributing cause.", "",
                 markdown_table(["Pair", "Valid", "Over limit"],
                                [[str(i), str(p["compared"]), str(p["failures"])] for i, p in enumerate(pairs, 1)])]
        if alerts:
            lines.extend(["", "## Cases over the limit", "", markdown_table(
                ["Case", "Failed pairs", "Valid pairs", "Median current / baseline", "Repeated"],
                [[r["case"], ", ".join(map(str, r["failed_pairs"])), str(r["valid_pairs"]),
                  f"{r['median_ratio']:.4f}", "yes" if r["repeated"] else "no"] for r in alerts])])
        if args.suite == "imgproc":
            lines.extend(["", "GAUSSIANBLUR matrix cases with historical `3x3_*` keys run a 5×5 kernel."])
        if errors:
            lines.extend(["", "## Invalid evidence", ""] + [f"- {s}" for s in errors + missing + added])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"benchmark_report: internal suite={args.suite} pairs={len(pairs)} compared={len(comparisons)} "
          f"failures={failures} repeated={summary['repeated']} errors={len(errors)} exit={code}")
    return code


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
    p_internal.add_argument("--baseline", required=True, action="append")
    p_internal.add_argument("--current", required=True, action="append")
    p_internal.add_argument("--stable", action="store_true", help="Check the frozen inventory and sampling.")
    p_internal.add_argument("--control", action="store_true", help="Label measurements of one binary against itself.")
    p_internal.add_argument("--output-md", default="")
    p_internal.add_argument("--output-json", default="")
    p_internal.add_argument("--max-slowdown", default="0.08")

    p_opencv = sub.add_parser("opencv-compare", help="Render an OpenCV compare CSV.")
    p_opencv.add_argument("--suite", required=True)
    p_opencv.add_argument("--compare", required=True)
    p_opencv.add_argument("--output-md", default="")
    p_opencv.add_argument("--output-json", default="")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "internal":
        return compare_internal(args)
    if args.mode == "opencv-compare":
        return render_opencv_compare(args)
    raise SystemExit(f"unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
