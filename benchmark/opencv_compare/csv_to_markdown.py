#!/usr/bin/env python3

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
from decimal import Decimal
from pathlib import Path
from typing import Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render cvh vs OpenCV compare CSV to Markdown")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Input CSV path")
    source.add_argument("--runs", type=Path, help="Directory with three full run-N.csv and run-N.meta.json pairs")
    source.add_argument("--retained-runs", type=Path, help="Check three retained Core runs against the 5% spread limit")
    p.add_argument("--output", required=True, help="Output Markdown path")
    p.add_argument("--meta", default="", help="Optional metadata JSON path")
    p.add_argument("--title", default="cvh vs OpenCV Benchmark Report", help="Markdown title")
    return p.parse_args()


def to_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def read_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError(f"Duplicate column in {path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed record in {path} at line {reader.line_num}")
            rows.append(row)
    return rows


def combine_runs(directory: Path, output: Path, retained=False):
    """Keep the complete timing pair from the middle OpenCV/cvh ratio per case."""
    if not output.name.endswith(".en.md"):
        raise ValueError("Use a new .en.md output path for a snapshot")
    base = output.name[:-len(".en.md")]
    csv_path = output.with_name(base + ".csv")
    meta_path = output.with_name(base + ".meta.json")
    if any(p.exists() for p in (output, csv_path, meta_path)):
        raise ValueError("Refusing to replace an existing snapshot")

    profile = "stable" if retained else "full"
    ops = ["CORE_MAT_NEON_RETAINED"] if retained else []
    config = None
    runs = []
    timestamps = []
    for i in range(1, 4):
        meta = json.loads((directory / f"run-{i}.meta.json").read_text(encoding="utf-8"))
        timestamps.append(meta.pop("generated_at_utc"))
        meta.pop("output_csv", None)
        meta.pop("output_md", None)
        if config is None:
            config = meta
        if meta != config or meta["profile"] != profile or (meta["ops"] or []) != ops or meta["impls"] != ["cvh_auto"]:
            raise ValueError(f"Expected matching {profile} product-auto configurations at run {i}")
        rows = read_rows(directory / f"run-{i}.csv")
        if not rows or (runs and len(rows) != len(runs[0])):
            raise ValueError(f"Missing cases in run {i}")
        if timestamps[-1] in timestamps[:-1] or rows in runs:
            raise ValueError(f"Repeated timestamp or identical measurements in run {i}")
        runs.append(rows)

    if retained:
        required = dict(build_type="Release", threads=1, warmup=5, iters=100, repeats=5)
        if any(config.get(k) != v for k, v in required.items()):
            raise ValueError("Expected single-thread retained Release sampling")
        keys = sorted(tuple(r[k] for k in ("op", "variant", "depth", "channels", "layout", "shape"))
                      for r in runs[0])
        digest = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
        if digest != "8e616ba1640ef503a73d26b9f1663ce11870b223dbc39ec51d6c6798eb2c003a":
            raise ValueError("Retained Core case inventory changed")
    timings = {"cvh_ms", "opencv_ms", "speedup"}
    selected = []
    for number, group in enumerate(zip(*runs), 2):
        row = group[0]
        identity = row.keys() - timings
        if any(r.keys() != row.keys() or any(r[k] != row[k] for k in identity) for r in group[1:]):
            raise ValueError(f"Case, status, route or checksum mismatch at CSV line {number}")
        if row["impl"] != "cvh_auto" or row["profile"] != profile or row["status"] not in ("OK", "UNSUPPORTED"):
            raise ValueError(f"Unexpected mode or status at CSV line {number}")
        if row["status"] == "OK" and not all(0 < float(r[k]) < math.inf for r in group for k in timings):
            raise ValueError(f"Invalid timing at CSV line {number}")
        index = sorted(range(3), key=lambda j: float(group[j]["speedup"]))[1]
        result = dict(group[index], source_run=index + 1)
        if retained:
            checksum = row["note"].partition(";checksum=")[2]
            if (row["status"] != "OK" or row["suite"] != "core_mat" or not checksum.isdecimal()
                    or row["dispatch_path"] != "neon" or row["isa_observed"] != "neon"
                    or not row.get("algorithm_path", "").strip() or not row.get("kernel_route", "").strip()):
                raise ValueError(f"Invalid retained route or checksum at CSV line {number}")
            times = [Decimal(r["cvh_ms"]) for r in group]
            result.update(min_cvh_ms=min(times), max_cvh_ms=max(times),
                          spread=f"{max(times) / min(times) - 1:.8f}",
                          gate="pass" if 100 * max(times) <= 105 * min(times) else "fail")
        selected.append(result)

    output.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=selected[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    config.update(
        output_csv=csv_path.name,
        output_md=output.name,
        run_timestamps_utc=timestamps,
        aggregation="median of three OpenCV/cvh ratios per case",
    )
    if retained:
        config.update(spread_limit=0.05, failures=sum(r["gate"] == "fail" for r in selected))
    meta_path.write_text(json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return csv_path, meta_path


def row_suite(row: dict) -> str:
    suite = (row.get("suite", "") or "").strip().lower()
    if suite:
        return suite
    return "core_mat" if (row.get("op", "") or "").startswith("MAT_") else "imgproc"


def row_algorithm(row: dict) -> str:
    return (
        (row.get("algorithm_path", "") or "").strip()
        or (row.get("dispatch_path", "") or "").strip()
        or "unknown"
    )


def row_dispatch(row: dict) -> str:
    return (row.get("dispatch_path", "") or "").strip() or "unknown"


def row_isa(row: dict) -> str:
    return (row.get("isa_observed", "") or "").strip() or "unknown"


def row_kernel_route(row: dict) -> str:
    return (
        (row.get("kernel_route", "") or "").strip()
        or row_dispatch(row)
    )


def geometric_mean(values) -> float:
    positive = [x for x in values if x > 0.0]
    if not positive:
        return 0.0
    return math.exp(sum(math.log(x) for x in positive) / len(positive))


def md_table(headers, rows):
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def render_report(rows, title: str, input_path: Path, meta_path: Optional[Path] = None) -> str:
    supported = [r for r in rows if r.get("status", "") == "OK"]
    unsupported = [r for r in rows if r.get("status", "") != "OK"]
    meta = {}
    if meta_path and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    speedups = [to_float(r.get("speedup", "0")) for r in supported if to_float(r.get("speedup", "0")) > 0.0]
    cvh_faster = sum(1 for x in speedups if x > 1.0)
    opencv_faster_or_equal = sum(1 for x in speedups if x <= 1.0)
    geo_speedup = geometric_mean(speedups)
    median_speedup = statistics.median(speedups) if speedups else 0.0
    def group_result(op_names) -> str:
        values = [
            to_float(r.get("speedup", "0"))
            for r in supported
            if r.get("op", "") in op_names
            and to_float(r.get("speedup", "0")) > 0.0
        ]
        ratio = geometric_mean(values)
        if ratio <= 0.0:
            return "no valid cases"
        if ratio > 1.0:
            return f"CVH `~{ratio:.2f}x`"
        return f"OpenCV `~{(1.0 / ratio):.2f}x`"

    match_template_has_ui = any(
        r.get("op", "") == "MATCH_TEMPLATE"
        and row_dispatch(r) == "opencv_ui"
        for r in supported
    )
    histogram_has_fastpath = any(
        r.get("op", "") in {"CALC_HIST", "COMPARE_HIST"}
        and row_algorithm(r) == "header_fastpath"
        for r in supported
    )
    if match_template_has_ui and histogram_has_fastpath:
        histogram_template_cause = (
            "Template matching uses UI correlation and squared-window integrals; histogram paths use typed scans and method-specialized double reductions"
        )
        histogram_template_follow_up = (
            "Keep histogram/template numeric and dispatch coverage stable, then continue with random fills"
        )
    elif match_template_has_ui:
        histogram_template_cause = (
            "Template matching now uses a method-specialized UI correlation path and squared-window integral; histogram construction and comparison remain scalar"
        )
        histogram_template_follow_up = (
            "Keep template matching correctness and dispatch coverage stable, then prioritize histogram construction"
        )
    else:
        histogram_template_cause = (
            "Histogram and direct-spatial template kernels have no CVH UI fast path in v0.1"
        )
        histogram_template_follow_up = (
            "Prioritize template matching by absolute runtime, then histogram construction"
        )
    point_transform_ratios = [
        to_float(r.get("speedup", "0"))
        for r in supported
        if r.get("op", "") in {"TRANSFORM", "PERSPECTIVE_TRANSFORM"}
    ]
    point_transforms_optimized = (
        point_transform_ratios and min(point_transform_ratios) >= 0.25
    )
    random_has_fastpath = any(
        r.get("op", "") in {"RANDU", "RANDN"}
        and row_algorithm(r) == "header_fastpath"
        for r in supported
    )
    if point_transforms_optimized and random_has_fastpath:
        random_transform_cause = (
            "Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels"
        )
        random_transform_follow_up = (
            "Keep transform and random statistical/dispatch coverage stable"
        )
    elif point_transforms_optimized:
        random_transform_cause = (
            "Point transforms use prepacked coefficients and channel-specialized continuous spans; random fills remain scalar public-header paths"
        )
        random_transform_follow_up = (
            "Keep point-transform numeric coverage stable and prioritize random-fill loop structure"
        )
    else:
        random_transform_cause = (
            "The v0.1 implementations are scalar public-header paths; upstream uses optimized RNG and transform kernels"
        )
        random_transform_follow_up = (
            "Treat the focused P2-P0 report as optimization prioritization, not a release gate"
        )
    connected_component_ratios = [
        to_float(r.get("speedup", "0"))
        for r in supported
        if r.get("op", "")
        in {"CONNECTED_COMPONENTS", "CONNECTED_COMPONENTS_WITH_STATS"}
    ]
    connected_components_optimized = (
        connected_component_ratios
        and min(connected_component_ratios) >= 0.25
    )
    contour_ratios = [
        to_float(r.get("speedup", "0"))
        for r in supported
        if r.get("op", "") == "FIND_CONTOURS"
    ]
    contours_optimized = contour_ratios and min(contour_ratios) >= 0.25
    if connected_components_optimized and contours_optimized:
        regions_cause = (
            "Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace"
        )
        regions_follow_up = (
            "Keep label/statistics and contour ordering fixed, then continue with point transforms"
        )
    elif connected_components_optimized:
        regions_cause = (
            "Connected components now use row-pointer union-find, vector canonicalization, and fused statistics; contour discovery remains the scan-heavy scalar hotspot"
        )
        regions_follow_up = (
            "Keep label/statistics ordering fixed and prioritize contour workspace and discovery scans"
        )
    else:
        regions_cause = (
            "CVH currently favors explicit scalar correctness and deterministic ordering over specialized scans"
        )
        regions_follow_up = (
            "Separate scan-heavy region work from micro shape primitives when selecting fast paths"
        )

    generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    implementations = sorted({(r.get("impl", "") or "unknown") for r in rows})
    auto_mode = implementations == ["cvh_auto"]
    auto_present = "cvh_auto" in implementations
    ui_forced = implementations == ["cvh_ui"]
    scalar_forced = implementations == ["cvh_scalar"]

    lines = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"Generated at (UTC): `{generated_at}`")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("- `cvh` is a pure header-only library; every CVH row enters through the public `cvh::headers` API.")
    if auto_mode:
        lines.append("- The benchmark uses product `Auto` dispatch with eligible specialized kernels, OpenCV UI and scalar fallbacks.")
    elif ui_forced:
        lines.append("- The benchmark forces `OpenCVUIOnly`; the CVH implementation label is `cvh_ui`.")
    elif scalar_forced:
        lines.append("- The benchmark forces `ScalarOnly`; the CVH implementation label is `cvh_scalar`.")
    else:
        lines.append(f"- The report contains these CVH runtime modes: `{', '.join(implementations)}`.")
    if auto_present:
        lines.append("- Direct architecture-specific dispatch is allowed and recorded. `CVH algorithm`, `CVH dispatch`, `Observed ISA`, and stage-level `Kernel route` remain separate fields; unavailable ISA observation is reported as `unknown` rather than inferred from the host.")
    else:
        lines.append("- Direct architecture-specific dispatch is rejected. `CVH algorithm`, `CVH dispatch`, `Observed ISA`, and stage-level `Kernel route` are separate fields; unavailable ISA observation is reported as `unknown` rather than inferred from the host.")
    lines.append("- Both libraries run on the same host with matching case parameters.")
    if any(r.get("op") in ("RANDU", "RANDN") for r in rows):
        lines.append("- Random fills use independent streams with matching distribution parameters.")
    lines.append("")

    lines.append("## Comparison Model")
    lines.append("")
    lines.append("| Layer | Current Implementation | Meaning in This Report |")
    lines.append("| --- | --- | --- |")
    lines.append("| Public candidate | `cvh::headers` | Runtime mode is recorded by the implementation label (`cvh_auto`, `cvh_ui`, or `cvh_scalar`) |")
    lines.append("| Vector dialect | OpenCV Universal Intrinsics | Portable UI kernels selected by the compiler and intrinsics layer |")
    lines.append("| Public fallback | Header-only scalar or generic fast path | Separate algorithm and dispatch fields |")
    lines.append("| Reference | Upstream OpenCV `core` / `imgproc` | Matching dimensions, borders, parameters and thread setting |")
    lines.append("")

    if meta:
        lines.append("## Run Configuration")
        lines.append("")
        lines.append(f"- Profile: `{meta.get('profile', 'unknown')}`")
        meta_impls = meta.get("impls", [])
        if isinstance(meta_impls, list) and meta_impls:
            lines.append(f"- CVH implementation: `{', '.join(meta_impls)}`")
        lines.append(
            f"- Sampling: `warmup={meta.get('warmup', 'n/a')}, iters={meta.get('iters', 'n/a')}, repeats={meta.get('repeats', 'n/a')}`"
        )
        lines.append(f"- Threads: `{meta.get('threads', 'n/a')}`")
        lines.append(
            f"- OpenMP: `dynamic={meta.get('omp_dynamic', 'n/a')}, proc_bind={meta.get('omp_proc_bind', 'n/a')}`"
        )
        lines.append(f"- Host: `{meta.get('system', 'n/a')} {meta.get('arch', 'n/a')}`")
        lines.append(f"- CPU: `{meta.get('cpu_model', 'n/a')}`")
        lines.append(f"- Compiler: `{meta.get('compiler', 'n/a')}`")
        lines.append(f"- Build type: `{meta.get('build_type', 'n/a')}`")
        lines.append(
            f"- CVH commit: `{meta.get('repo_git_commit', 'unknown')}`"
            f"{' + dirty' if meta.get('repo_git_dirty', False) else ''}"
        )
        lines.append(
            f"- OpenCV: `{meta.get('opencv_version', 'unknown')}`, commit "
            f"`{meta.get('opencv_git_commit', 'unknown')}`"
            f"{' + dirty' if meta.get('opencv_git_dirty', False) else ''}"
        )
        if meta.get("aggregation"):
            lines.append(
                f"- The [summary CSV]({input_path.name}) uses the {meta['aggregation']}. "
                "Both timings come from the same run, identified by `source_run`. "
                f"The [metadata]({meta_path.name}) lists all three timestamps."
            )
        else:
            lines.append(f"- Raw data: `{input_path.name}`; metadata: `{meta_path.name if meta_path else 'n/a'}`")
        lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total cases: `{len(rows)}`; valid: `{len(supported)}`; unsupported: `{len(unsupported)}`.")
    lines.append(f"- `OpenCV/CVH` geometric mean: `{geo_speedup:.4f}`; median: `{median_speedup:.4f}`.")
    lines.append(f"- CVH faster: `{cvh_faster}`; OpenCV faster or equal: `{opencv_faster_or_equal}`.")
    lines.append("")

    suite_summary_rows = []
    for suite in ("core_mat", "imgproc"):
        suite_speedups = [
            to_float(r.get("speedup", "0"))
            for r in supported
            if row_suite(r) == suite and to_float(r.get("speedup", "0")) > 0.0
        ]
        if suite_speedups:
            suite_summary_rows.append(
                [
                    suite,
                    str(len(suite_speedups)),
                    f"{geometric_mean(suite_speedups):.4f}",
                    f"{statistics.median(suite_speedups):.4f}",
                    str(sum(1 for x in suite_speedups if x > 1.0)),
                    str(sum(1 for x in suite_speedups if x <= 1.0)),
                ]
            )
    if suite_summary_rows:
        lines.append(
            md_table(
                ["Suite", "Cases", "geometric mean OpenCV/CVH", "median", "CVH faster", "OpenCV faster/equal"],
                suite_summary_rows,
            )
        )
        lines.append("")

    if not meta.get("aggregation"):
        lines.append("## Performance Priorities")
        lines.append("")
        lines.append("The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.")
        lines.append("")
        lines.append(
            md_table(
                ["Area", "This Report", "Primary Cause", "Follow-up Boundary"],
                [
                    [
                        "`GEMM`",
                        group_result({"GEMM"}),
                        "The default upstream build can use Accelerate/LAPACK; this is not a pure SIMD comparison against built-in OpenCV UI kernels",
                        "Keep the header-only boundary explicit when evaluating future improvements",
                    ],
                    [
                        "filter / derivative",
                        group_result({"BOX_FILTER", "FILTER2D", "GAUSSIAN", "SEP_FILTER2D", "SCHARR", "LAPLACIAN", "SPATIAL_GRADIENT"}),
                        "CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size",
                        "Prioritize shared row/column work and fused U8-to-S16/F32 kernels",
                    ],
                    [
                        "nonlinear",
                        group_result({"BILATERAL_FILTER", "MEDIAN_BLUR", "STACK_BLUR"}),
                        "Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag",
                        "Separate pixel-kernel cost from memory-access cost using absolute runtime",
                    ],
                    [
                        "pyramid",
                        group_result({"PYR_DOWN", "PYR_UP", "BUILD_PYRAMID"}),
                        "The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels",
                        "Reuse the current ring infrastructure and avoid full-image temporaries",
                    ],
                    [
                        "geometry",
                        group_result({"CONVERT_MAPS", "REMAP", "WARP_AFFINE", "WARP_PERSPECTIVE"}),
                        "Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work",
                        "Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels",
                    ],
                    [
                        "reduction",
                        group_result({"MEAN_STD_DEV", "NORM", "REDUCE"}),
                        "Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths",
                        "Split gates by variant; do not trade precision for a better aggregate ratio",
                    ],
                    [
                        "P2 random / point transform",
                        group_result({"RANDU", "RANDN", "TRANSFORM", "PERSPECTIVE_TRANSFORM"}),
                        random_transform_cause,
                        random_transform_follow_up,
                    ],
                    [
                        "P2 regions / contours / shape",
                        group_result({"CONNECTED_COMPONENTS", "CONNECTED_COMPONENTS_WITH_STATS", "FIND_CONTOURS", "BOUNDING_RECT", "CONTOUR_AREA", "ARC_LENGTH", "APPROX_POLY_DP", "CONVEX_HULL", "IS_CONTOUR_CONVEX", "MOMENTS"}),
                        regions_cause,
                        regions_follow_up,
                    ],
                    [
                        "P2 histogram / template",
                        group_result({"CALC_HIST", "COMPARE_HIST", "MATCH_TEMPLATE"}),
                        histogram_template_cause,
                        histogram_template_follow_up,
                    ],
                ],
            )
        )
        lines.append("")

    lines.append("## CVH Dispatch Route Overview")
    lines.append("")
    lines.append("Each operator summarizes the recorded algorithm, dispatch and observed ISA. The detailed tables include the kernel route for each case.")
    lines.append("")
    for suite in ("core_mat", "imgproc"):
        suite_rows = [r for r in supported if row_suite(r) == suite]
        if not suite_rows:
            continue
        lines.append(f"### `{suite}`")
        lines.append("")
        op_names = sorted({r.get("op", "") for r in suite_rows})
        op_rows = []
        for op in op_names:
            values = [
                to_float(r.get("speedup", "0"))
                for r in suite_rows
                if r.get("op", "") == op and to_float(r.get("speedup", "0")) > 0.0
            ]
            algorithms = sorted({row_algorithm(r) for r in suite_rows if r.get("op", "") == op})
            dispatches = sorted({row_dispatch(r) for r in suite_rows if r.get("op", "") == op})
            isas = sorted({row_isa(r) for r in suite_rows if r.get("op", "") == op})
            ratio = geometric_mean(values)
            winner = f"CVH `{ratio:.2f}x`" if ratio > 1.0 else f"OpenCV `{(1.0 / ratio):.2f}x`"
            op_rows.append(
                [
                    op,
                    ", ".join(algorithms),
                    ", ".join(dispatches),
                    ", ".join(isas),
                    str(len(values)),
                    f"{ratio:.4f}",
                    winner,
                ]
            )
        lines.append(
            md_table(
                ["Op", "CVH algorithm", "CVH dispatch", "Observed ISA", "Cases", "geometric mean OpenCV/CVH", "Leader"],
                op_rows,
            )
        )
        lines.append("")

    lines.append("## Detailed Results")
    lines.append("")
    lines.append("Some cases use fixed labels such as `headers_baseline` and `header_fastpath`. These labels alone cannot identify which instructions ran. Only `Observed ISA` reports direct ISA observations.")
    lines.append("")
    for suite in ("core_mat", "imgproc"):
        suite_rows = [r for r in supported if row_suite(r) == suite]
        if not suite_rows:
            continue
        lines.append(f"### `{suite}`")
        lines.append("")
        supported_sorted = sorted(
            suite_rows,
            key=lambda r: (
                r.get("op", ""),
                r.get("variant", ""),
                r.get("depth", ""),
                int(r.get("channels", "0")),
                r.get("layout", ""),
                r.get("shape", ""),
            ),
        )
        table_rows = []
        for r in supported_sorted:
            table_rows.append(
                [
                    r.get("op", ""),
                    r.get("variant", "") or "default",
                    row_algorithm(r),
                    row_dispatch(r),
                    row_isa(r),
                    row_kernel_route(r),
                    r.get("depth", ""),
                    r.get("channels", ""),
                    r.get("layout", "continuous") or "continuous",
                    r.get("shape", ""),
                    f"{to_float(r.get('cvh_ms', '0')):.6f}",
                    f"{to_float(r.get('opencv_ms', '0')):.6f}",
                    f"{to_float(r.get('speedup', '0')):.4f}",
                    r.get("note", ""),
                ]
            )
        lines.append(
            md_table(
                ["Op", "Variant", "CVH algorithm", "CVH dispatch", "Observed ISA", "Kernel route", "Depth", "Ch", "Layout", "Shape", "CVH ms", "OpenCV ms", "OpenCV/CVH", "Note"],
                table_rows,
            )
        )
        lines.append("")

    if unsupported:
        lines.append("## Unsupported Cases")
        lines.append("")
        unsupported_rows = []
        for r in unsupported:
            unsupported_rows.append(
                [
                    row_suite(r),
                    r.get("op", ""),
                    r.get("variant", "") or "default",
                    r.get("shape", ""),
                    r.get("status", ""),
                    r.get("note", ""),
                ]
            )
        lines.append(md_table(["Suite", "Op", "Variant", "Shape", "Status", "Note"], unsupported_rows))
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Ratios use `OpenCV time / CVH time`: values above `1` mean CVH is faster, and values below `1` mean OpenCV is faster.")
    lines.append("- Table timings use the minimum per-iteration time across repeats to reduce system-noise effects; this report is not a cross-machine ranking.")
    lines.append("- Mat cases compare matching allocation/reuse semantics; imgproc cases align input dimensions, types, kernels, borders, and primary parameters.")
    lines.append("- Historical CSV files without `algorithm_path`, `isa_observed`, or `kernel_route` remain renderable: their old dispatch label is used as the algorithm and stage-route fallback, and ISA is shown as `unknown`.")
    lines.append("- `headers_baseline` and `header_fastpath` both refer to the public header target.")
    lines.append("- Raw CSV and metadata files are reproducible run artifacts; date-named Markdown files are milestone snapshots.")

    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    out_path = Path(args.output)
    if args.runs or args.retained_runs:
        if args.meta:
            raise ValueError("--runs reads metadata from the run directory")
        in_path, meta_path = combine_runs(args.runs or args.retained_runs, out_path, bool(args.retained_runs))
    else:
        in_path = Path(args.input)
        meta_path = Path(args.meta) if args.meta else None

    if not in_path.exists():
        raise ValueError(f"input CSV not found: {in_path}")

    rows = read_rows(in_path)
    if args.retained_runs:
        failures = sum(r["gate"] == "fail" for r in rows)
        report = (f"# Retained Core · three runs\n\n{failures} of {len(rows)} cases exceeded 5% "
                  "spread (maximum minus minimum, divided by minimum).\n\n"
                  f"[CSV]({in_path.name}) · [Metadata]({meta_path.name})\n\n")
        report += md_table(["Op", "Variant", "Depth", "Channels", "Layout", "Shape", "Spread", "Gate"],
                           [[r["op"], r["variant"], r["depth"], r["channels"], r["layout"], r["shape"],
                             f"{float(r['spread']):.2%}", r["gate"]] for r in rows]) + "\n"
    else:
        report = render_report(rows, args.title, in_path, meta_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"markdown_report_written: {out_path}")
    return 1 if args.retained_runs and failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, csv.Error, KeyError, TypeError) as error:
        print(f"Invalid comparison: {error}", file=sys.stderr)
        raise SystemExit(2)
