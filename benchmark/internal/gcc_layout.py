#!/usr/bin/env python3
"""Relink one GCC object set at four positions and replay all paired samples."""

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "common"))
import benchmark_report as report

POLICY = json.loads((BENCH / "gate_policy.json").read_text())["benchmark_framework"]["modes"]
STABLE = POLICY["internal_regression"]["stable"]
LIMIT = Fraction(STABLE["max_slowdown"])
FULL_INVENTORY = "45ab68fb4e7374c84506a265a254420d09660b15a2f5c141e19cde42b70b9b1c"
FULL_FIELDS = ("impl profile suite op variant algorithm_path dispatch_path isa_observed kernel_route "
               "depth channels layout shape cvh_ms opencv_ms speedup status note").split()
DRIVERS = {
    "internal": ("imgproc_header", "--profile stable --warmup 2 --iters 20 --repeats 5"),
    "full": ("opencv_compare", "--profile full --impl cvh_auto --threads 1 --warmup 2 --iters 10 --repeats 5"),
}
PROBES = ("downsample_kernelIh", "dispatch_threshold_typeIZNS1_25try_threshold_fastpath_u8",
          "reorder_threeIfLi3", "cvh12findContours")
SESSION_FIELDS = "start_utc cpu load1 session pad role binary_sha256 csv_sha256".split()
ORDERS = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
POSITIONS = ("0123", "3210", "1302", "2031", "2310", "0132")


def schedule(roles, pads):
    for i, order in enumerate(POSITIONS):
        indices = ORDERS[i] if len(roles) == 3 else ((0, 1) if i % 2 == 0 else (1, 0))
        for pos in order:
            for index in indices:
                yield i + 1, pads[int(pos)], roles[index]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols(executable):
    output = subprocess.check_output(["nm", "-S", "--defined-only", executable], text=True)
    found = {}
    for line in output.splitlines():
        if "cold" in line or not any(probe in line for probe in PROBES):
            continue
        address, size, kind, name = line.split()
        if kind in ("t", "T", "W") and int(size, 16) > 180:
            found[name] = [int(address, 16), int(size, 16)]
    return found


def validate_links(meta):
    layouts = meta["binaries"]
    original = layouts["0"]
    if (not meta["objects"] or meta["original"] != original["sha256"]
            or len(layouts) != 4 or len({v["sha256"] for v in layouts.values()}) != 4):
        raise ValueError("Invalid layout identities or original binary")
    hashes = [*meta["objects"].values(), *(v["sha256"] for v in layouts.values())]
    if any(not re.fullmatch("[a-f0-9]{64}", value) for value in hashes):
        raise ValueError("Invalid object or binary digest")
    probes = original["symbols"]
    if any(not any(p in k for k in probes) for p in PROBES):
        raise ValueError("Missing address probe")
    if any(binary["symbols"].keys() != probes.keys() for binary in layouts.values()):
        raise ValueError("Probe inventory changed")
    for name, (_, size) in probes.items():
        positions = set()
        for binary in layouts.values():
            address, length = binary["symbols"][name]
            if type(address) is not int or address < 0 or type(length) is not int or length <= 180:
                raise ValueError("Invalid probe address or length")
            if length != size:
                raise ValueError("Probe size changed")
            positions.add(address % 64)
        if positions != {0, 16, 32, 48}:
            raise ValueError(f"Insufficient address coverage for {name}")


def relink(build, dest, target):
    # Use a trusted, existing CMake link line. Never write into the input build.
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (build / "CMakeCache.txt").read_text(), re.M))
    required = {"CMAKE_BUILD_TYPE": "Release", "CMAKE_GENERATOR": "Unix Makefiles",
                "CVH_ENABLE_OPTIMIZATION": "ON", "CVH_BUILD_BENCHMARKS": "ON"}
    if any(cache.get(k) != v for k, v in required.items()):
        raise ValueError(f"Expected an optimized Release Unix Makefiles build in {build}")
    link = build / "CMakeFiles" / (target + ".dir") / "link.txt"
    args = [a for a in shlex.split(link.read_text()) if not a.startswith("-Wl,--dependency-file=")]
    compiler = cache["CMAKE_CXX_COMPILER"]
    if (args[:3] != [compiler, "-O3", "-DNDEBUG"] or args[args.index("-o") + 1] != target
            or subprocess.check_output([compiler, "-dumpmachine"], text=True).strip() != "x86_64-linux-gnu"):
        raise ValueError("Expected native GCC x86-64 Linux with standard Release flags")
    flags = (link.parent / "flags.make").read_text()
    if not re.search(r"^CXX_FLAGS = -O3 -DNDEBUG -std=c\+\+17$", flags, re.M):
        raise ValueError("Expected the same default Release C++17 compilation flags")
    inputs = set(build / a for a in args if a.endswith((".o", ".a", ".so")))
    if not any(p.suffix == ".o" for p in inputs) or len({p.name for p in inputs}) != len(inputs):
        raise ValueError("Expected unique CMake object filenames")

    def sources():
        return {p.name: digest(p) for p in sorted(inputs)}

    meta = dict(original=digest(build / target), objects=sources(), binaries={})
    dest.mkdir()
    for pad in (0, 16, 32, 48, 64):
        exe = dest / f"L{pad}"
        cmd = list(args)
        cmd[cmd.index("-o") + 1] = str(exe)
        if pad:
            obj = dest / "padding.o"
            asm = f'.text\n.balign 16\n.fill {pad},1,0x90\n.section .note.GNU-stack,"",@progbits\n'
            subprocess.run([compiler, "-x", "assembler", "-c", "-o", obj, "-"], input=asm, text=True, check=True)
            cmd.insert(3, str(obj))
        subprocess.run(cmd, cwd=build, check=True)
        probes = symbols(exe)
        # Startup code can add its own padding. Count actual addresses only.
        if any(all(prev["symbols"][k][0] % 64 == a % 64 for k, (a, _) in probes.items())
               for prev in meta["binaries"].values()):
            exe.unlink()
            continue
        meta["binaries"][str(pad)] = dict(sha256=digest(exe), symbols=probes)
        if len(meta["binaries"]) == 4:
            break
    if meta["objects"] != sources() or meta["original"] != digest(build / target):
        raise ValueError("Build inputs changed during relinking")
    validate_links(meta)
    return meta


def measure(args):
    target, flags = DRIVERS[args.driver]
    dest = args.work.resolve()
    dest.mkdir(parents=True)
    raw = dest / "raw"
    raw.mkdir()
    layouts = {}
    roles = ["baseline", "candidate", "second"][:len(args.builds)]
    for role, build in zip(roles, args.builds):
        layouts[role] = relink(build.resolve(), dest / role, "cvh_benchmark_" + target)
    pads = list(layouts["baseline"]["binaries"])
    if any(list(m["binaries"]) != pads for m in layouts.values()):
        raise ValueError("Input builds produced different pad sets")
    (raw / "links.json").write_text(json.dumps(layouts, indent=2) + "\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="false", OMP_PROC_BIND="close", OPENBLAS_NUM_THREADS="1")
    with (raw / "sessions.csv").open("x") as log:
        log.write(",".join(SESSION_FIELDS) + "\n")
        for i, pad, role in schedule(roles, pads):
            binary = dest / role / ("L" + pad)
            if digest(binary) != layouts[role]["binaries"][pad]["sha256"]:
                raise ValueError(f"Binary changed during measurement: {binary}")
            path = raw / role / ("L" + pad) / f"s{i}.csv"
            path.parent.mkdir(exist_ok=True, parents=True)
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            load = os.getloadavg()[0]
            subprocess.run(["taskset", "-c", str(args.cpu), binary, *flags.split(), "--output", path],
                           env=env, check=True, stdout=subprocess.DEVNULL)
            print(stamp, args.cpu, load, i, pad, role, digest(binary), digest(path), sep=",", file=log, flush=True)
    return raw



def check_internal_pair(ref, row, driver):
    report.check_pair(ref, row, [ref, ref])
    # Imgproc records finer kernel selection in note even for a fixed dispatch.
    if driver == "internal" and ref["note"] != row["note"]:
        raise ValueError(f"Changed route note for {report.short_case(row)}")


def load_times(path, driver, reference):
    if driver in ("internal", "core_mat"):
        suite = "imgproc" if driver == "internal" else "core_mat"
        rows = report.internal_rows(str(path), suite)
        errors = []
        report.validate_stable(rows, suite, STABLE, str(path), errors)
        if errors:
            raise ValueError(errors[0])
        for key, row in rows.items():
            if row["status"] == "OK":
                minimum, median_ms = Decimal(row["min_ms"]), Decimal(row["median_ms"])
                if not minimum.is_finite() or not median_ms.is_finite() or not 0 < minimum <= median_ms:
                    raise ValueError(f"Invalid minimum or median timing: {path}")
                ref = reference[key] if reference else row
                check_internal_pair(ref, row, driver)
        field = "median_ms"
    else:
        keys = "suite op variant depth channels layout shape status".split()
        with path.open(newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != FULL_FIELDS:
                raise ValueError(f"Unexpected full CSV columns: {path}")
            data = list(reader)
        inventory = sorted(tuple(r[k] for k in keys) for r in data)
        if hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest() != FULL_INVENTORY:
            raise ValueError(f"Full inventory mismatch: {path}")
        rows = {}
        for row in data:
            key = tuple(row[k] for k in keys)
            if (None in row or None in row.values() or row["impl"] != "cvh_auto" or row["profile"] != "full"
                    or not all(row[k].strip() for k in ("algorithm_path", "dispatch_path", "kernel_route", "isa_observed"))):
                raise ValueError(f"Invalid mode or route: {path}")
            if row["status"] == "OK":
                for k in ("cvh_ms", "opencv_ms", "speedup"):
                    if not 0 < float(row[k]) < float("inf"):
                        raise ValueError(f"Invalid {k}: {path}")
            if reference and any(row[k] != reference[key][k] for k in row.keys() - {"cvh_ms", "opencv_ms", "speedup"}):
                raise ValueError(f"Route or identity changed: {path}")
            rows[key] = row
        field = "cvh_ms"
    return rows, {k: Decimal(r[field]) for k, r in rows.items() if r["status"] == "OK"}


def classify(base, trial):
    """Rows are layouts. Columns are matched sessions within one layout."""
    # Keep exact decimals through both even-sized medians and threshold decisions.
    base, trial = ([[Fraction(t) for t in row] for row in group] for group in (base, trial))
    a, b = ([median(row) for row in group] for group in (base, trial))
    hits = [sum(y > (1 + LIMIT) * x for x, y in zip(left, right)) for left, right in zip(base, trial)]
    # This interval includes every combination of observed layout medians.
    low, high = min(b) / max(a), max(b) / min(a)
    verdict = "within_limit" if high <= 1 + LIMIT and not any(hits) else "unresolved"
    if min(b) > (1 + LIMIT) * max(a) and all(h == len(row) for h, row in zip(hits, base)):
        verdict = "persistent_loss"
    elif max(b) < (1 - LIMIT) * min(a) and not any(hits):
        verdict = "consistent_gain"

    def display(ratio):
        return f"{Decimal(ratio.numerator) / Decimal(ratio.denominator):.6f}"

    return dict(misses=sum(hits), misses_by_layout=" ".join(map(str, hits)),
                baseline_spread=display(max(a) / min(a) - 1), candidate_spread=display(max(b) / min(b) - 1),
                low=display(low), high=display(high), balanced_ratio=display(median(b) / median(a)),
                crosses_limit=low <= 1 + LIMIT < high, evidence=verdict)


def read_layouts(raw, driver, anchors=None, fingerprints=None):
    """Validate the whole experiment. Without serial anchors require one common route."""
    builds = json.loads((raw / "links.json").read_text())
    roles = list(builds)
    if (len(roles) not in (2, 3) or roles[0] != "baseline"
            or not all(re.fullmatch("[a-z0-9_]+", role) for role in roles)):
        raise ValueError("Expected baseline and one or two candidates in measurement order")
    pads = list(builds["baseline"]["binaries"])
    for meta in builds.values():
        validate_links(meta)
        if list(meta["binaries"]) != pads or pads not in (["0", "16", "32", "48"], ["0", "16", "32", "64"]):
            raise ValueError("Inconsistent layouts")
    with (raw / "sessions.csv").open() as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != SESSION_FIELDS:
            raise ValueError("Invalid session columns")
        sessions = list(reader)
    for session in sessions:
        if None in session or None in session.values() or not 0 <= float(session["load1"]) < float("inf"):
            raise ValueError("Invalid session data")
        datetime.strptime(session["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
    expected = list(schedule(roles, pads))
    if ([(int(s["session"]), s["pad"], s["role"]) for s in sessions] != expected
            or len({s["cpu"] for s in sessions}) != 1 or not sessions[0]["cpu"].isdecimal()
            or any(a["start_utc"] >= b["start_utc"] for a, b in zip(sessions, sessions[1:]))):
        raise ValueError("Missing, reordered or inconsistent sessions")
    if anchors is not None:
        if roles != ["baseline", "candidate"] or set(anchors) != set(roles):
            raise ValueError("Expected the two serial revisions")
        for role, (binary, cpu, _) in anchors.items():
            if binary != builds[role]["original"] or cpu != sessions[0]["cpu"]:
                raise ValueError(f"Layout does not match serial {role} binary or CPU")
    reference, data = {}, {}
    if fingerprints is None:
        fingerprints = set()
    manifest = dict(driver=driver, cpu=int(sessions[0]["cpu"]), pads=pads, limit=STABLE["max_slowdown"],
                    flags=DRIVERS[driver][1], files={}, results={})
    for (i, pad, role), record in zip(expected, sessions):
        path = raw / role / ("L" + pad) / f"s{i}.csv"
        if (record["binary_sha256"] != builds[role]["binaries"][pad]["sha256"]
                or digest(path) != record["csv_sha256"]):
            raise ValueError(f"Binary or timing digest mismatch: {path}")
        manifest["files"][str(path.relative_to(raw))] = record["csv_sha256"]
        rows, values = load_times(path, driver, anchors[role][2] if anchors else reference)
        if not reference:
            reference = rows
        sig = tuple(sorted(values.items()))
        if sig in fingerprints:
            raise ValueError(f"Reused run: {path}")
        fingerprints.add(sig)
        data[role, pad, i] = values

    manifest["files"]["links.json"] = digest(raw / "links.json")
    manifest["files"]["sessions.csv"] = digest(raw / "sessions.csv")
    return roles, reference, data, manifest


def analyze(raw, driver, out):
    roles, reference, data, manifest = read_layouts(raw, driver)
    pads = manifest["pads"]

    def matrix(role, key):
        return [[data[role, pad, i][key] for i in range(1, 7)] for pad in pads]

    summary = []
    for role in roles[1:]:
        for key, first in reference.items():
            if first["status"] != "OK":
                continue
            a, b = matrix("baseline", key), matrix(role, key)
            row = dict(candidate=role, case=report.short_case(first),
                       dispatch=first["dispatch_path"], isa=first.get("isa_observed", "unknown"),
                       algorithm=first.get("algorithm_path", ""), kernel=first.get("kernel_route", ""))
            row.update(classify(a, b))
            for tag, group in (("baseline", a), ("candidate", b)):
                for pad, samples in zip(pads, group):
                    row[f"{tag}_L{pad}_ms"] = median(samples)
            summary.append(row)
        cases = [r for r in summary if r["candidate"] == role]
        manifest["results"][role] = dict(
            cases=len(cases), comparisons=24 * len(cases), misses=sum(r["misses"] for r in cases),
            crosses_limit=sum(r["crosses_limit"] for r in cases),
            repeated_original=sum(r["misses_by_layout"].split()[0] == "6" for r in cases),
            all_pairs=sum(r["misses"] == 24 for r in cases),
            persistent_loss=sum(r["evidence"] == "persistent_loss" for r in cases),
            consistent_gain=sum(r["evidence"] == "consistent_gain" for r in cases))
    manifest["exit_code"] = int(any(r["misses"] for r in summary))
    out.mkdir(parents=True)
    with (out / "layout.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    manifest["summary_sha256"] = digest(out / "layout.csv")
    (out / "layout.meta.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["results"]))
    return manifest["exit_code"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--driver", choices=DRIVERS, required=True)
    cli.add_argument("--output", type=Path, required=True, help="New report directory")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path, help="Existing raw directory")
    source.add_argument("--builds", nargs="+", type=Path, help="Baseline then one or two trusted CMake builds")
    cli.add_argument("--cpu", type=int)
    cli.add_argument("--work", type=Path, help="New measurement directory")
    args = cli.parse_args()
    if args.builds and (len(args.builds) not in (2, 3) or args.cpu is None or args.cpu < 0 or not args.work):
        cli.error("--builds requires two or three builds, --cpu and --work")
    if args.output.exists():
        cli.error("Report directory already exists")
    try:
        return analyze(args.replay or measure(args), args.driver, args.output)
    except (OSError, csv.Error, ArithmeticError, ValueError, TypeError, KeyError, IndexError,
            subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
