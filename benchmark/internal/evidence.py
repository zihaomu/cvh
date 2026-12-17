#!/usr/bin/env python3
"""Recheck the collected P8 sessions before displaying their independent decisions."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import benchmark_report as report


def prefix(suite, session):
    return suite if session == 1 else f"{suite}_s{session}"


def supplement(block):
    for suite in ("core_mat", "imgproc"):
        for session in (1, 2, 3):
            summary = json.loads((block / (prefix(suite, session) + "_summary.json")).read_text())
            if summary["exit_code"] or any(item["slowdown"] > 0.04 for item in summary["top_regressions"]):
                return True
    return False


def verify(root):
    blocks = list((root / "internal").glob("*/meta.json"))
    if len(blocks) != 1:
        raise ValueError("expected one completed build pair")
    block = blocks[0].parent
    meta = json.loads(blocks[0].read_text())
    env = dict(line.split("=", 1) for line in (root / "environment.txt").read_text().splitlines() if "=" in line)
    revisions = [env["baseline"], env["CVH_BENCHMARK_CVH_COMMIT"]]
    if (meta["current_dirty"] or meta["build_type"] != "Release" or meta["profile"] != "stable"
            or not all(rev.startswith(meta[key]) for rev, key in zip(revisions, ("baseline_commit", "current_commit")))):
        raise ValueError("inconsistent build metadata")
    hashes = (root / "binaries.sha256").read_text().splitlines()
    if len(hashes) != 4 or len({line.split(maxsplit=1)[1] for line in hashes}) != 4:
        raise ValueError("incomplete binary evidence")
    rounds = 6 if supplement(block) else 3
    if len(list(block.glob("*_summary.json"))) != 2 * rounds:
        raise ValueError("unexpected number of paired summaries")
    table = []
    blocked = False
    with tempfile.TemporaryDirectory() as tmp:
        for session in range(1, rounds + 1):
            for suite in ("core_mat", "imgproc"):
                stem = prefix(suite, session)
                args = argparse.Namespace(suite=suite, baseline=str(block / (stem + "_baseline.csv")),
                    current=str(block / (stem + "_current.csv")), output_json=Path(tmp) / "summary.json",
                    output_md=None, p8_stable=True, max_slowdown="0.08", revisions=revisions,
                    reference_prefix=str(block / suite) if session > 1 else "")
                with contextlib.redirect_stdout(io.StringIO()):
                    code = report.compare_internal(args)
                old = json.loads((block / (stem + "_summary.json")).read_text())
                new = json.loads(args.output_json.read_text())
                for key in ("compared", "failures", "missing", "added", "exit_code", "legacy_exit_code",
                            "exact", "top_regressions", "revisions", "max_slowdown"):
                    if new[key] != old[key]:
                        raise ValueError(f"{stem} inconsistent {key}")
                v = new["validation"]
                for key in ("errors", "status", "checksum_changes", "dispatch_changes", "p8_stable"):
                    if v[key] != old["validation"][key]:
                        raise ValueError(f"{stem} inconsistent {key}")
                if code > 1:
                    raise ValueError(f"{stem} unusable evidence")
                blocked |= bool(code)
                table.append([str(session), "AB" if session % 2 else "BA", suite, v["status"],
                              str(new["failures"]), str(new["exact"]["failures"]),
                              str(len(v["checksum_changes"])), str(code)])
    return blocked, report.markdown_table(
        ["Pair", "Order", "Suite", "Data", "Legacy misses", "Exact misses", "Checksums to review", "Exit"], table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    if args.supplement:
        print("yes" if supplement(args.root) else "no")
        return 0
    try:
        blocked, table = verify(args.root)
    except (ValueError, KeyError, OSError, IndexError) as error:
        print(f"Collection incomplete. Release blocked. {error}")
        return 2
    print("### Internal header suite replay\n\nCollection complete. Release " +
          ("blocked." if blocked else "requires independent review.") + "\n\n" + table)
    return int(blocked and args.require_pass)


if __name__ == "__main__":
    sys.exit(main())
