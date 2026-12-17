#!/usr/bin/env python3
"""Collect independent, order-balanced diagnostics using the internal header suites."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import benchmark_report as report

INVENTORY = HERE.parent / "opencv_compare/results/2026-12-17-p8-gate/apple-m5/aa"
FIELDS = (*report.CASE_FIELDS, "allocation_mode")
STATEFUL = {"RANDU", "RANDN", "ACCUMULATE_WEIGHTED"}
TARGET_NS = 1_000_000
LIMIT = 1 << 26


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return "|".join(row[field] for field in FIELDS)


def inventory(suite):
    if suite == "layout":
        rows = []
        for row in inventory("core_mat"):
            if row["op"] != "MAT_RESHAPE":
                continue
            if row["shape"] == "32x32C1":
                variants = ("prepare", "kernel", "public")
            elif row["shape"].startswith("1920x1080"):
                variants = ("vector_construct", "pointer_construct", "vector_assign",
                            "pointer_assign", "assign_only")
            else:
                continue
            rows.extend(dict(row, op="LAYOUT_COST", variant=v, allocation_mode="reuse") for v in variants)
        return rows
    config = json.loads((HERE.parent / "gate_policy.json").read_text())
    policy = config["benchmark_framework"]["modes"]["internal_regression"]["p8_stable"]
    errors = []
    rows = report.internal_rows(INVENTORY / f"{suite}_baseline.csv", suite, errors, policy)
    if errors:
        raise ValueError(errors)
    return list(rows.values())


def select(rows, groups):
    available = {key(r) for r in rows if r["status"] == "OK"}
    if not groups:
        return available
    focus = report.read_csv(HERE / "focus.csv")
    if set(groups) - {r["group"] for r in focus}:
        raise ValueError("unknown focus group")
    keys = [key(r) for r in focus if r["group"] in groups]
    if not keys or len(keys) != len(set(keys)) or not set(keys) <= available:
        raise ValueError("empty, duplicate or out-of-suite selection")
    return set(keys)


def resize(calls, lower):
    # Keep an even number of calls for alternating create. Bound failed pilots.
    if lower >= 2 * TARGET_NS:
        return calls
    need = max(calls * 2, (calls * 2 * TARGET_NS + max(1, lower) - 1) // max(1, lower))
    return min(LIMIT, 1 << (min(need, calls * 16) - 1).bit_length())


def parse_batches(path, indices, repeats):
    samples = {}
    for line in path.read_text().splitlines():
        index, *values = map(int, line.split())
        if index in samples or len(values) != repeats or min(values) < 0:
            raise ValueError(f"invalid sample sequence at {index}")
        samples[index] = values
    if samples.keys() != set(indices):
        raise ValueError("missing or unexpected batches")
    return samples


def execute(binary, rows, calls, repeats, folder):
    supported = [r for r in rows if r["status"] == "OK"]
    plan = folder / "schedule"
    table = folder / "result.csv"
    plan.write_text("".join(f"{calls.get(i, -102 if r['op'] in STATEFUL else -2)} {key(r)}\n"
                            for i, r in enumerate(supported)))
    env = dict(os.environ, CVH_PAIRED_PLAN=str(plan), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    extra = ["--ops", "LAYOUT"] if rows[0]["op"] == "LAYOUT_COST" else []
    subprocess.run([binary, *extra, "--profile", "stable", "--warmup", "2", "--iters", "20",
                    "--repeats", str(repeats), "--output", table], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    measured = report.read_csv(table)
    if measured and measured[0].get("mode") != "paired":
        raise ValueError("expected a paired benchmark from benchmark/internal/build_revision.sh")
    fields = (*FIELDS, "pixels", "elements", "status", "threads", "implementation", "schema_version")
    if len(measured) != len(rows):
        raise ValueError("inventory length changed")
    for ref, row in zip(rows, measured):
        if row["mode"] != "paired" or any(row[k] != ref[k] for k in fields):
            raise ValueError(f"inventory changed at {key(ref)}")
    ok = [r for r in measured if r["status"] == "OK"]
    samples = parse_batches(Path(str(table) + ".ns"), calls, repeats)
    for i, row in enumerate(ok):
        expected = (calls[i], 2, repeats) if i in calls else (0, 0, 0)
        if (tuple(int(row[k]) for k in ("iters", "warmup", "repeats")) != expected
                or not row["checksum"].isdigit() or not row["dispatch_path"]):
            raise ValueError(f"invalid timing metadata for {key(row)}")
    return ok, samples


def evaluate(a, b, calibrated):
    valid = not calibrated or min(a + b) >= TARGET_NS
    x, y = median(a), median(b)
    if not valid or not x or not y:
        return "invalid", ""
    return ("over" if 100 * y > 108 * x else "within"), y / x


def collect(args):
    started = time.monotonic()
    rows = inventory(args.suite)
    selected = select(rows, args.groups)
    supported = [r for r in rows if r["status"] == "OK"]
    keys = [key(r) for r in supported]
    indices = [i for i, k in enumerate(keys) if k in selected]
    calibrated = bool(args.groups) or args.suite == "layout"
    if calibrated and any(supported[i]["op"] in STATEFUL for i in indices):
        raise ValueError("stateful cases require stable call counts")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    binaries = {"A": args.baseline.resolve(), "B": args.current.resolve()}
    hashes = {s: digest(path) for s, path in binaries.items()}
    meta = dict(mode="calibrated" if calibrated else "grouped", suite=args.suite,
                binary_sha256=hashes, binaries={s: p.name for s, p in binaries.items()},
                platform=platform.platform(), groups=args.groups, group_size=args.group_size,
                threads=1, warmup=2, target_ns=TARGET_NS if calibrated else None,
                inventory_sha256=(hashlib.sha256("\n".join(keys).encode()).hexdigest()
                                  if args.suite == "layout" else digest(INVENTORY / f"{args.suite}_baseline.csv")),
                cases=len(indices), collection="incomplete", release="diagnostic_only")
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    checks = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp, (out / "batches.csv").open("w") as raw, \
            (out / "pairs.csv").open("w") as result:
        batches = csv.writer(raw, lineterminator="\n")
        pairs = csv.writer(result, lineterminator="\n")
        batches.writerow(["phase", "round", "group", "order", "side", "key", "calls", "checksum",
                          "dispatch", "batch_ns"])
        pairs.writerow(["round", "group", "order", "key", "calls", "baseline_ns", "current_ns",
                        "timing", "ratio", "checksum_changed", "dispatch_changed"])

        def run(phase, number, group, order, calls, repeats):
            data = {}
            for side in order:
                actual, samples = execute(binaries[side], rows, calls, repeats, Path(tmp))
                fingerprint = [(r["checksum"], r["dispatch_path"]) for r in actual]
                expected = checks.setdefault(side, fingerprint)
                if fingerprint != expected:
                    drift = [keys[i] for i, x in enumerate(fingerprint) if x != expected[i]]
                    raise ValueError(f"{side} checksum or dispatch drift: {drift}")
                for i in calls:
                    batches.writerow([phase, number, group, order, side, keys[i], calls[i],
                                      *fingerprint[i], " ".join(map(str, samples[i]))])
                raw.flush()
                data[side] = samples
            return data

        if calibrated:
            calls = {}
            for i in indices:
                estimate = max(1, round(float(supported[i]["median_ms"]) * 1e6))
                calls[i] = max(2, 1 << ((2 * TARGET_NS + estimate - 1) // estimate - 1).bit_length())
            for attempt in range(1, 7):
                pilot = run("pilot", attempt, 0, "AB", calls, 3)
                updated = {i: resize(n, min(pilot["A"][i] + pilot["B"][i])) for i, n in calls.items()}
                if calls == updated or attempt == 6:
                    break
                calls = updated
            if any(min(pilot["A"][i] + pilot["B"][i]) < TARGET_NS for i in calls):
                raise ValueError("pilot could not reach the minimum batch duration")
        else:
            calls = dict.fromkeys(indices, 20)
        size = args.group_size or len(indices)
        rounds = 6 if calibrated else args.rounds
        repeats = 15 if calibrated else 5
        meta.update(iterations={keys[i]: n for i, n in calls.items()}, rounds=rounds, repeats=repeats)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        invalid = over = changes = 0
        for number in range(1, rounds + 1):
            order = "AB" if number % 2 else "BA"
            for start in range(0, len(indices), size):
                part = {i: calls[i] for i in indices[start:start + size]}
                group = start // size + 1
                data = run("test", number, group, order, part, repeats)
                for i, n in part.items():
                    a, b = data["A"][i], data["B"][i]
                    state, ratio = evaluate(a, b, calibrated)
                    checksum, dispatch = [x != y for x, y in zip(checks["A"][i], checks["B"][i])]
                    invalid += state == "invalid"
                    over += state == "over"
                    changes += checksum
                    pairs.writerow([number, group, order, keys[i], n, median(a), median(b),
                                    state, ratio, int(checksum), int(dispatch)])
                result.flush()
            print(f"{args.suite} {number}/{rounds} cumulative invalid={invalid} over={over} changes={changes}", flush=True)
    if any(digest(binary) != hashes[side] for side, binary in binaries.items()):
        raise ValueError("binary changed during collection")
    if hashes["A"] == hashes["B"] and checks["A"] != checks["B"]:
        raise ValueError("identical binary produced different checksums or dispatch")
    with (out / "inventory.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["key", "checksum_a", "dispatch_a", "checksum_b", "dispatch_b"])
        for i, k in enumerate(keys):
            writer.writerow([k, *checks["A"][i], *checks["B"][i]])
    meta.update(collection="complete", seconds=time.monotonic() - started, invalid=invalid, over=over,
                checksum_changes=changes, files={f.name: digest(f) for f in out.glob("*.csv")})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("core_mat", "imgproc", "layout"), required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", help="Calibrate exact keys in named focus.csv groups.")
    parser.add_argument("--group-size", type=int, default=0, help="Zero runs the suite in one process per side.")
    parser.add_argument("--rounds", choices=(1, 3, 6), type=int, default=3)
    args = parser.parse_args()
    if args.group_size < 0:
        parser.error("group size must be nonnegative")
    collect(args)
