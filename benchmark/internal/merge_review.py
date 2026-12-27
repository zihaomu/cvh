#!/usr/bin/env python3
"""Review two independent stable Imgproc series without changing either gate."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys

import attribution as timing

ROUNDS = range(1, 7)
PRIORITY = ("clear", "manual_review", "retest", "block")


def ratios(times, key, denominator="a"):
    return [Fraction(times[i, "b"][key]) / Fraction(times[i, denominator][key]) for i in ROUNDS]


def check_windows(original, repeat, layouts, placements):
    def window(folder):
        runs = json.loads((folder / "timing.json").read_text())["runs"]
        return datetime.fromisoformat(runs[0]["utc"]), datetime.fromisoformat(runs[-1]["finish"])

    windows = [window(p) for p in (original, repeat, *placements)]
    if windows[1][0] < windows[0][1]:
        raise ValueError("The repeat must follow the original series")
    if layouts:
        # Old layout logs record start times only, with second precision.
        with (layouts / "sessions.csv").open() as stream:
            starts = [datetime.strptime(r["start_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                      for r in csv.DictReader(stream)]
        windows.append((starts[0], starts[-1]))
    windows.sort()
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("Overlapping measurement series on the same CPU")


def check_repeat(anchors, other):
    for role in anchors:
        binary, cpu, rows = anchors[role]
        if (binary, cpu) != other[role][:2] or rows.keys() != other[role][2].keys():
            raise ValueError("Different executable, CPU or inventory on repeat")
        for key, row in rows.items():
            if row["status"] == "OK":
                timing.layout.check_internal_pair(row, other[role][2][key], "internal")


def disposition(first, second, target, gains, proof, observed):
    """Classify one complete case. Never pool slow pairs across cases."""
    serial = first["failed_pairs"] or second["failed_pairs"]
    missed = serial or first["layout_misses"]
    if first["changed_route"] and not target:
        return "block", "undeclared_route"
    if target and missed:
        return "block", "target_loss"
    if first.get("evidence") == "persistent_loss":
        return "block", "persistent_loss"
    if first["control_failures"] or second["control_failures"]:
        return "retest", "control_loss"
    if first["control_scatter"] or second["control_scatter"]:
        return "retest", "control_scatter"
    if target and not gains:
        return "retest", "gain_unconfirmed"
    if not missed:
        return "clear", "within_limit"
    if first["machine_overlap"] or second["machine_overlap"]:
        return "retest", "machine_overlap"
    if not proof or not proof["placement_reproduced"]:
        return "retest", "placement_unproven" if first["layout_sensitive"] else "unexplained"
    # X/Y only reproduce the original link. Never extend the result to other pads.
    if any(first["layout_failed_pairs"][1:]):
        return "retest", "other_positions"
    # No extra margin. A single extreme restoration cannot explain a persistent loss.
    if any(max(group) > Fraction(proof["restored_max"]) or median(group) > Fraction(proof["restored_median"])
           for group in observed):
        return "retest", "larger_than_reproduced"
    return "manual_review", "confirmed_collateral"


def review(original, repeat, targets, layouts=None, placements=()):
    if placements and not layouts:
        raise ValueError("--placement requires --layout")
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Expected distinct OP/VARIANT targets")
    seen = set()
    first, anchors, before, matrix = timing.evaluate(original, "internal", layouts, seen)
    second, other, after, _ = timing.evaluate(repeat, "internal", None, seen)
    check_repeat(anchors, other)
    proofs = {}
    if placements:
        links = timing.checked_links(layouts, first)
        for raw in placements:
            proof, values = timing.review_placement(raw, links, anchors, before, first["cases"])
            name = proof["case"]
            if name in proofs:
                raise ValueError("Duplicate placement case")
            x, y = proof["positions"][:2]
            restored = [values[i, y, "b"] / values[i, x, "a"] for i in ROUNDS]
            proof.update(restored_max=str(max(restored)), restored_median=str(median(restored)))
            proofs[name] = proof
    check_windows(original, repeat, layouts, placements)

    inventory = anchors["baseline"][2]
    selectors = {key: row["op"] + "/" + row["variant"] for key, row in inventory.items() if row["status"] == "OK"}
    if not set(targets) <= set(selectors.values()):
        raise ValueError("Unknown or unsupported OP/VARIANT target")
    index = [{row["case"]: row for row in report["cases"]} for report in (first, second)]
    if any(len(rows) != len(selectors) for rows in index):
        raise ValueError("Ambiguous case name")

    cases = []
    for key, selector in selectors.items():
        name = timing.layout.report.short_case(inventory[key])
        old, new = (rows[name] for rows in index)
        target = selector in targets
        notes = {role: anchor[2][key]["note"] for role, anchor in anchors.items()}
        changed = old["changed_route"] or notes["baseline"] != notes["candidate"]
        groups = [ratios(series, key) for series in (before, after)]
        gains = [median(ratios(series, key, role)) for series in (before, after) for role in "ac"] if target else []
        gain = max(gains) < 1 if target else None
        proof = proofs.get(name)
        observed = []
        if proof:
            zero = [Fraction(matrix["candidate", "0", i][key]) /
                    Fraction(matrix["baseline", "0", i][key]) for i in ROUNDS]
            observed = [*groups, zero]
            proof["observed"] = {label: dict(median=str(median(group)), maximum=str(max(group)))
                                 for label, group in zip(("original", "repeat", "zero"), observed)}
        state, reason = disposition(dict(old, changed_route=changed), new, target, gain, proof, observed)
        cases.append(dict(case=name, target=target, repeated_gain=gain, decision=state, reason=reason,
                          changed_route=changed, notes=notes,
                          target_ratios=list(map(float, gains)), worst_ratio=float(max(map(max, groups))),
                          placement_reproduced=bool(proof and proof["placement_reproduced"])))
    decision = max((r["decision"] for r in cases), key=PRIORITY.index)
    return dict(decision=decision, targets=sorted(targets), counts=Counter(r["reason"] for r in cases),
                cases=cases, original=first, repeat=second, placements=list(proofs.values()),
                exit_code=first["exit_code"] or second["exit_code"] or int(decision != "clear"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--repeat", type=Path, required=True)
    cli.add_argument("--target", action="append", required=True, metavar="OP/VARIANT")
    cli.add_argument("--layout", type=Path)
    cli.add_argument("--placement", type=Path, action="append", default=[])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    try:
        result = review(args.runs, args.repeat, args.target, args.layout, args.placement)
        text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(text + "\n")
        print(result["decision"], dict(result["counts"]))
        return result["exit_code"]
    except (OSError, ArithmeticError, csv.Error, ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
