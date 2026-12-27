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


def check_run(path, run, last):
    start, end = (datetime.fromisoformat(run[k]) for k in ("utc", "finish"))
    if (start.utcoffset() is None or end.utcoffset() is None or start >= end or (last and start < last)
            or type(run["load"]) not in (int, float) or not 0 <= run["load"] < float("inf")
            or layout.digest(path) != run["sha256"]):
        raise ValueError(f"Invalid timestamp, load or digest for {path}")
    return end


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
        last = check_run(path, run, last)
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


def placement_positions(meta, links):
    """Verify the focused symbol manifests against the four suite links per build."""
    builds = [meta["binaries"][r] for r in "ab"]
    origins = [obj["suite"]["0"]["address"] for obj in builds] + [obj["isolated"]["address"] for obj in builds]
    positions = [hex(addr + 4096) for addr in origins]
    if len(set(positions)) != 4:
        raise ValueError("Need four distinct placement targets")
    hashes = [meta["source_sha256"], meta["focus_patch"]]
    binaries, kernels = set(), set()
    for obj, side in zip(builds, ("baseline", "candidate")):
        hashes.extend(obj[k] for k in ("focused_object_sha256", "assembly_sha256", "assembly_slice_sha256"))
        suite, moved = obj["suite"], obj["controlled"]
        if ({p: item["binary"] for p, item in suite.items()}
                != {p: item["sha256"] for p, item in links[side]["binaries"].items()}
                or set(moved) != set(positions)):
            raise ValueError("Placement does not match suite links or positions")
        fixed = set()
        for pos, item in moved.items():
            if (hex(item["address"]) != pos or type(item["shift"]) is not int or item["shift"] < 0
                    or item["address"] != obj["isolated"]["address"] + item["shift"]):
                raise ValueError("Wrong kernel placement")
            fixed.add((item["others_sha256"], item["others"], item["caller_address"]))
        if len(fixed) != 1:
            raise ValueError("Other symbols moved during placement")
        for item in [*suite.values(), obj["isolated"], *moved.values()]:
            if (any(type(item[k]) is not int or item[k] <= 0 for k in
                    ("address", "size", "instruction_count", "caller_address", "calls", "others"))
                    or item["offset"] != item["address"] % 64 or item["binary"] in binaries
                    or item["caller_address"] == item["address"]):
                raise ValueError("Invalid placement symbol or repeated binary")
            binaries.add(item["binary"])
            kernels.add((item["normalized_sha256"], item["size"], item["instruction_count"], item["calls"]))
            hashes.extend(item[k] for k in ("binary", "normalized_sha256", "others_sha256"))
    if len(kernels) != 1 or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("Changed kernel or invalid placement digest")
    return positions


def placement_contrasts(times, positions, eligible):
    """Cross-position contrasts reuse the same samples. They never replace paired timings."""
    def compare(left, right):
        return [times[(i,) + right] / times[(i,) + left] for i in range(1, 7)]

    matched = {}
    clean = True
    x, y = positions[:2]
    for p in ["original", *positions]:
        b, c = (compare((p, "a"), (p, r)) for r in "bc")
        result = signals(b, c)
        matched[p] = {k: result[k] for k in ("failed_pairs", "control_failures", "control_scatter")}
        matched[p].update(candidate=list(map(float, b)), control=list(map(float, c)))
        if max(b + c) > LIMIT or (p in (x, y) and min(b + c) * LIMIT < 1):
            clean = False
    contrasts = dict(restored=compare((x, "a"), (y, "b")), reversed=compare((y, "a"), (x, "b")),
                     within_a=compare((x, "a"), (y, "a")), within_b=compare((x, "b"), (y, "b")))
    reproduced = (eligible and clean and median(contrasts["reversed"]) * LIMIT < 1
                  and all(median(contrasts[k]) > LIMIT for k in ("restored", "within_a", "within_b")))
    return dict(eligible=eligible, matched_clean=clean, placement_reproduced=reproduced, matched=matched,
                contrasts={k: dict(ratios=list(map(float, v)), median=float(median(v)),
                                   failed_pairs=[i for i, t in enumerate(v, 1) if t > LIMIT])
                           for k, v in contrasts.items()})


def review_placement(raw, links, anchors, serial, cases):
    meta = json.loads((raw / "timing.json").read_text())
    if (meta["cpu"] != anchors["baseline"][1] or meta["driver"] != "internal"
            or meta["flags"] != DRIVERS["internal"][1] or set(meta["binaries"]) != {"a", "b"}
            or meta["symbol"] == meta["caller"]
            or not all(isinstance(meta[k], str) and meta[k].strip() for k in ("symbol", "caller", "gcc"))):
        raise ValueError("Invalid placement driver, CPU or build")
    positions = placement_positions(meta, links)
    runs = [(i, "original", "abc"[k]) for i, seq in enumerate(layout.ORDERS, 1) for k in seq]
    runs.extend(layout.schedule("abc", positions))
    if len(meta["runs"]) != len(runs):
        raise ValueError("Incomplete placement series")
    metrics = {"min_ms", "median_ms", "mpix_per_sec", "melems_per_sec", "gb_per_sec"}
    times, seen = {}, set()
    last = key = None
    for (i, pos, role), run in zip(runs, meta["runs"]):
        build = meta["binaries"]["b" if role == "b" else "a"]
        link = build["isolated"] if pos == "original" else build["controlled"][pos]
        name = f"s{i}{role}-{pos}.csv"
        if ((run["pair"], run["position"], run["role"], run["file"]) != (i, pos, role, name)
                or run["binary"] != link["binary"]):
            raise ValueError("Invalid placement order or binary")
        path = raw / name
        last = check_run(path, run, last)
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            row, = reader
            if reader.fieldnames != list(row) or None in row or None in row.values():
                raise ValueError("Invalid placement CSV")
        if key is None:
            key = layout.report.row_key(row)
        ref = anchors["candidate" if role == "b" else "baseline"][2][key]
        layout.report.check_pair(ref, row, [ref, ref])
        if (list(row) != list(ref) or meta["env"]["CVH_FOCUS"] != row["op"]
                or any(row[k] != ref[k] for k in ref.keys() - metrics)):
            raise ValueError("Placement case does not match suite")
        sample = Fraction(row["min_ms"]), Fraction(row["median_ms"])
        if not 0 < sample[0] <= sample[1] or sample in seen:
            raise ValueError("Invalid or reused placement timing")
        seen.add(sample)
        times[i, pos, role] = sample[1]
    case = layout.report.short_case(ref)
    target, = (r for r in cases if r["case"] == case)
    ratios = [Fraction(serial[i, "b"][key]) / Fraction(serial[i, "a"][key]) for i in range(1, 7)]
    if not target["failed_pairs"]:
        raise ValueError("Placement review requires a measured candidate miss")
    eligible = (target["layout_sensitive"] and not target["changed_route"] and not target["machine_overlap"]
                and target["evidence"] != "persistent_loss" and median(ratios) > LIMIT)
    result = placement_contrasts(times, positions, eligible)
    result.update(case=case, symbol=meta["symbol"], positions=positions, timing_sha256=layout.digest(raw / "timing.json"))
    return result, times


def evaluate(raw, driver, layouts, seen):
    """Replay raw data with a shared set of run fingerprints across experiments."""
    data = None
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
    return info, anchors, times, data


def checked_links(layouts, info):
    if layout.digest(layouts / "links.json") != info["layout"]["files"]["links.json"]:
        raise ValueError("Changed suite link manifest")
    return json.loads((layouts / "links.json").read_text())


def analyze(raw, driver, layouts, out, placement=None):
    info, anchors, times, _ = evaluate(raw, driver, layouts, set())
    if placement:
        info["placement_review"], _ = review_placement(
            placement, checked_links(layouts, info), anchors, times, info["cases"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(info, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    print(f"{driver}: {info['failures']}/{info['compared']} over limit, control={info['control_failures']}, "
          f"layout={info['layout_failures']}, exit={info['exit_code']}")
    print("Broad same-binary slowdowns:", info["unstable_control_pairs"])
    if placement:
        print("placement_reproduced", info["placement_review"]["placement_reproduced"])
    if layouts:
        for signal in ("layout_sensitive", "operator_candidate"):
            print(signal, sum(r[signal] for r in info["cases"]))
    return info["exit_code"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--driver", choices=DRIVERS, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--layout", type=Path, help="Optional raw GCC layout directory for these binaries")
    cli.add_argument("--placement", type=Path, help="Isolated matched-address trials for an internal --layout replay")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Replay the directory containing timing.json")
    source.add_argument("--builds", nargs=2, type=Path, help="Trusted baseline and candidate Release builds")
    cli.add_argument("--cpu", type=int, help="Linux CPU for taskset")
    cli.add_argument("--work", type=Path, help="New raw directory for measurements")
    args = cli.parse_args()
    if args.placement and not (args.runs and args.layout and args.driver == "internal"):
        cli.error("--placement requires --runs, --layout and --driver internal")
    if args.output.exists() or (args.cpu is not None and args.cpu < 0):
        cli.error("Use a new output path and a nonnegative CPU")
    if bool(args.builds) != bool(args.work) or (args.runs and args.cpu is not None):
        cli.error("Use --work and optional --cpu only with --builds")
    try:
        if args.builds:
            measure(args.builds, args.driver, "auto" if args.cpu is None else str(args.cpu), args.work)
        return analyze(args.runs or args.work, args.driver, args.layout, args.output, args.placement)
    except (OSError, csv.Error, ArithmeticError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
