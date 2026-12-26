#!/usr/bin/env python3
"""Diagnose stable timing failures using interleaved A/B/A runs and optional GCC layouts."""

import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import itertools
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import monotonic_ns

import gcc_layout as layout

DRIVERS = dict(layout.DRIVERS, core_mat=("core_mat_header", layout.DRIVERS["internal"][1]))
LIMIT = 1 + layout.LIMIT
ROUTE = ("algorithm_path", "dispatch_path", "kernel_route", "isa_observed")


def measure(builds, driver, cpu, work):
    from resource import RUSAGE_CHILDREN, getrusage

    target, flags = DRIVERS[driver]
    for root in builds:
        cache = (root / "CMakeCache.txt").read_text()
        for field, value in (("CMAKE_BUILD_TYPE", "Release"), ("CVH_ENABLE_OPTIMIZATION", "ON"),
                             ("CVH_BUILD_BENCHMARKS", "ON")):
            if not re.search(rf"^{field}:\w+={value}$", cache, re.M):
                raise ValueError(f"Expected {field}={value} in {root}")
    binary = {k: path / ("cvh_benchmark_" + target) for k, path in zip("abc", [*builds, builds[0]])}
    hashes = {k: layout.digest(path) for k, path in binary.items()}
    if hashes["a"] == hashes["b"]:
        raise ValueError("Use the standalone control for identical executables")
    order = ["".join("abc"[i] for i in indices) for indices in layout.ORDERS]
    meta = dict(driver=driver, cpu=cpu, flags=flags, binary_sha256=hashes, order=order, runs=[], usage=True)
    work.mkdir(parents=True)
    prefix = [] if cpu == "auto" else ["taskset", "-c", cpu]
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="false", OMP_PROC_BIND="close", OPENBLAS_NUM_THREADS="1")
    for i, seq in enumerate(order, 1):
        for role in seq:
            path = work / f"s{i}{role}.csv"
            if layout.digest(binary[role]) != hashes[role]:
                raise ValueError("Executable changed during measurement")
            start = datetime.now(timezone.utc).isoformat()
            load = os.getloadavg()[0]
            before = getrusage(RUSAGE_CHILDREN)
            t0 = monotonic_ns()
            subprocess.run([*prefix, binary[role], *flags.split(), "--output", path],
                           env=env, stdout=subprocess.DEVNULL, check=True)
            wall_ns = monotonic_ns() - t0
            after = getrusage(RUSAGE_CHILDREN)
            cpu_ns = round(1e9 * ((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)))
            finish = datetime.now(timezone.utc).isoformat()
            meta["runs"].append(dict(file=path.name, utc=start, finish=finish, load=load, sha256=layout.digest(path),
                                     cpu_ns=cpu_ns, wall_ns=wall_ns, involuntary=after.ru_nivcsw - before.ru_nivcsw))
    (work / "timing.json").write_text(json.dumps(meta, indent=2) + "\n")


def read_series(raw, driver, seen):
    meta = json.loads((raw / "timing.json").read_text())
    hashes, cpu, order = meta["binary_sha256"], meta["cpu"], meta["order"]
    if (meta["driver"] != driver or meta["flags"] != DRIVERS[driver][1]
            or not re.fullmatch(r"auto|[0-9]+", cpu) or set(hashes) != set("abc")
            or any(not re.fullmatch("[0-9a-f]{64}", s) for s in hashes.values())
            or hashes["a"] != hashes["c"] or hashes["b"] == hashes["a"]):
        raise ValueError("Invalid driver, flags, CPU or same-binary control")
    if sorted(order) != ["".join(p) for p in itertools.permutations("abc")]:
        raise ValueError("Expected all six orders of a, b and c")
    expected = [(i, role) for i, seq in enumerate(order, 1) for role in seq]
    if [r["file"] for r in meta["runs"]] != [f"s{i}{role}.csv" for i, role in expected]:
        raise ValueError("Missing or reordered runs")

    refs, times, loads, usage = {}, {}, {}, {}
    last = None
    for (i, role), run in zip(expected, meta["runs"]):
        path = raw / run["file"]
        start, end = (datetime.fromisoformat(run[k]) for k in ("utc", "finish"))
        if (start.utcoffset() is None or end.utcoffset() is None or start >= end or (last and start < last)
                or type(run["load"]) not in (int, float) or not 0 <= run["load"] < float("inf")
                or layout.digest(path) != run["sha256"]):
            raise ValueError(f"Invalid timestamp, load or digest for {path}")
        last = end
        fields = ("cpu_ns", "wall_ns", "involuntary")
        if "usage" in meta or any(k in run for k in fields):
            costs = {k: run[k] for k in fields}
            if (meta.get("usage") is not True or any(type(x) is not int or x < 0 for x in costs.values())
                    or not costs["wall_ns"] or not costs["cpu_ns"]):
                raise ValueError(f"Invalid process counters for {path}")
            # A single-threaded process spent appreciable time off CPU. This may
            # include I/O or other waits. Never subtract it from measured latency.
            costs["off_cpu"] = costs["involuntary"] > 0 and costs["wall_ns"] > LIMIT * costs["cpu_ns"]
            usage[i, role] = costs
        side = "a" if role == "c" else role
        rows, values = layout.load_times(path, driver, refs.get(side, {}))
        refs.setdefault(side, rows)
        signature = tuple(sorted(values.items()))
        if signature in seen:
            raise ValueError(f"Reused run: {path}")
        seen.add(signature)
        times[i, role], loads[i, role] = values, run["load"]

    a, b = refs["a"], refs.get("b", refs["a"])
    if a.keys() != b.keys():
        raise ValueError("Different inventories")
    for key, row in a.items():
        if driver == "full":
            # Only the measured times and declared runtime route can differ across revisions.
            if any(row[k] != b[key][k] for k in row.keys() - {*ROUTE, "cvh_ms", "opencv_ms", "speedup"}):
                raise ValueError("Changed full case identity")
        elif row["status"] == "OK":
            layout.report.check_pair(row, b[key], [row, b[key]])
    anchors = {"baseline": (hashes["a"], cpu, a), "candidate": (hashes["b"], cpu, b)}
    return anchors, times, loads, usage


def separated(group):
    """One build has two placements whose entire sample ranges are separated."""
    return max(min(row) for row in group) > LIMIT * min(max(row) for row in group)


def signals(candidate, control, matrices=None):
    misses = [i for i, x in enumerate(candidate, 1) if x > LIMIT]
    noise = [i for i, x in enumerate(control, 1) if x > LIMIT or x * LIMIT < 1]
    row = dict(failed_pairs=misses, control_failures=[i for i, x in enumerate(control, 1) if x > LIMIT],
               control_scatter=noise, candidate_ratio=float(median(candidate)), control_ratio=float(median(control)),
               layout_misses=None, layout_sensitive=None, operator_candidate=None)
    if matrices:
        a, b = matrices
        across = layout.classify(a, b)
        sensitive = separated(a) or separated(b)
        failures = [[i for i, (x, y) in enumerate(zip(left, right), 1) if y > LIMIT * x]
                    for left, right in zip(a, b)]
        row.update(layout_misses=across["misses"], layout_failed_pairs=failures,
                   layout_by_pad=across["misses_by_layout"],
                   layout_sensitive=sensitive, evidence=across["evidence"],
                   operator_candidate=(len(misses) == len(candidate) and not noise
                                       and across["evidence"] == "persistent_loss"))
    return row


def analyze(raw, driver, layouts, out):
    seen = set()
    anchors, times, loads, usage = read_series(raw, driver, seen)
    base, trial = anchors["baseline"], anchors["candidate"]
    info = dict(driver=driver, limit=layout.STABLE["max_slowdown"], cpu=base[1],
                timing_sha256=layout.digest(raw / "timing.json"), baseline=base[0], candidate=trial[0])
    if layouts:
        if driver == "core_mat":
            raise ValueError("No core_mat layout driver")
        _, _, data, info["layout"] = layout.read_layouts(layouts, driver, anchors, seen)

    rounds = range(1, 7)
    table, pairs = [], []
    for i in rounds:
        pair = dict(pair=i, loads={r: loads[i, r] for r in "abc"})
        pair["usage"] = {r: usage[i, r] for r in "abc"} if usage else None
        for side in "bc":
            ratios = [Fraction(t) / Fraction(times[i, "a"][k]) for k, t in times[i, side].items()]
            pair[side] = dict(failures=sum(x > LIMIT for x in ratios), median_ratio=float(median(ratios)),
                              broad_slowdown=median(ratios) > LIMIT)
        pairs.append(pair)

    # A suite-wide shift in the A/A comparison is evidence of run-to-run
    # instability. Load averages alone cannot attribute a single case to load.
    unstable = [p["pair"] for p in pairs if p["c"]["broad_slowdown"]]
    off_cpu = {i for (i, _), costs in usage.items() if costs["off_cpu"]}
    for key in times[1, "a"]:
        ratios = [[Fraction(times[i, r][key]) / Fraction(times[i, "a"][key]) for i in rounds] for r in "bc"]
        matrices = None
        if layouts:
            matrices = [[[Fraction(data[r, p, i][key]) for i in rounds] for p in info["layout"]["pads"]]
                        for r in ("baseline", "candidate")]
        row = signals(*ratios, matrices)
        row["machine_overlap"] = [i for i in row["failed_pairs"] if i in unstable or i in off_cpu]
        if matrices and row["machine_overlap"]:
            row["operator_candidate"] = False
        row["case"] = layout.report.short_case(base[2][key])
        for name, side in (("baseline", base), ("current", trial)):
            row[name] = {k: side[2][key].get(k, "unknown") for k in ROUTE}
        row["changed_route"] = row["baseline"] != row["current"]
        table.append(row)
    failures = sum(p["b"]["failures"] for p in pairs)
    controls = sum(p["c"]["failures"] for p in pairs)
    other = sum(r["layout_misses"] or 0 for r in table)
    info.update(pairs=pairs, unstable_control_pairs=unstable, compared=len(table) * 6,
                failures=failures, control_failures=controls,
                layout_failures=other if layouts else None, cases=table, candidate_exit=int(bool(failures)),
                exit_code=int(bool(failures or controls or other)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(info, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    print(f"{driver}: {failures}/{info['compared']} over limit, control={controls}, "
          f"layout={info['layout_failures']}, exit={info['exit_code']}")
    print("Broad same-binary slowdowns:", unstable)
    if layouts:
        for signal in ("layout_sensitive", "operator_candidate"):
            print(signal, sum(r[signal] for r in table))
    return info["exit_code"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--driver", choices=DRIVERS, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--layout", type=Path, help="Optional raw GCC layout directory for these binaries")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Replay the directory containing timing.json")
    source.add_argument("--builds", nargs=2, type=Path, help="Trusted baseline and candidate Release builds")
    cli.add_argument("--cpu", type=int, help="Linux CPU for taskset")
    cli.add_argument("--work", type=Path, help="New raw directory for measurements")
    args = cli.parse_args()
    if args.output.exists() or (args.cpu is not None and args.cpu < 0):
        cli.error("Use a new output path and a nonnegative CPU")
    if bool(args.builds) != bool(args.work) or (args.runs and args.cpu is not None):
        cli.error("Use --work and optional --cpu only with --builds")
    try:
        if args.builds:
            measure(args.builds, args.driver, "auto" if args.cpu is None else str(args.cpu), args.work)
        return analyze(args.runs or args.work, args.driver, args.layout, args.output)
    except (OSError, csv.Error, ArithmeticError, ValueError, TypeError, KeyError, IndexError,
            subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
