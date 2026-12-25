"""Exercise both CLI reporters with frozen data and small fault injections."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BENCH = Path(__file__).resolve().parents[1]
ARCHIVE = BENCH / "opencv_compare/results/2026-12-25-p11-regressions"
REPORT = BENCH / "common/benchmark_report.py"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class GateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        root = next((ARCHIVE / "apple-m5/internal").glob("*/core_mat_baseline.csv")).parent
        self.case = read(root / "core_mat_baseline.csv")[0]
        self.case["median_ms"] = "1"

    def compare(self, pairs, expected, *options, suite="core_mat"):
        out = self.dir / "report.json"
        md = self.dir / "report.md"
        cmd = [sys.executable, REPORT, "internal", "--suite", suite, "--output-json", out, "--output-md", md, *options]
        for i, (a, b) in enumerate(pairs):
            for side, data in (("baseline", a), ("current", b)):
                if isinstance(data, Path):
                    path = data
                else:
                    path = self.dir / f"{side}{i}.csv"
                    write(path, data)
                cmd.extend(["--" + side, path])
        p = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(p.returncode, expected, p.stdout + p.stderr)
        result = json.loads(out.read_text())
        self.assertEqual(result["exit_code"], expected)
        self.assertTrue(md.read_text())
        return result

    def test_boundary_and_repetition(self):
        def pairs(*values):
            return [([self.case], [dict(self.case, median_ms=v)]) for v in values]

        self.compare(pairs("1.08"), 0)
        noisy = self.compare(pairs("1.080000001", "1.08", "0.99"), 1, "--control")
        self.assertEqual(noisy["alerts"][0]["failed_pairs"], [1])
        self.assertEqual(noisy["repeated"], 0)
        repeated = self.compare(pairs("1.09", "1.12", "1.10"), 1)
        self.assertEqual(repeated["repeated"], 1)
        self.assertEqual(repeated["alerts"][0]["median_ratio"], 1.1)

    def test_invalid_data_cannot_pass(self):
        for change in (dict(median_ms="0"), dict(median_ms="NaN"), dict(median_ms="inf"),
                       dict(dispatch_path="  "), dict(median_ms="-1"), dict(iters="1"), dict(checksum="22"),
                       dict(status="UNSUPPORTED"), dict(threads="2"), dict(shape="missing")):
            with self.subTest(change=change):
                self.compare([([self.case], [dict(self.case, **change)])], 2)
        self.compare([([self.case] * 2, [self.case])], 2)
        self.compare([([self.case], [self.case])] * 3, 2, "--stable")
        self.compare([([self.case], [self.case])], 2, "--max-slowdown", "NaN")
        changed = dict(self.case, dispatch_path="different")
        self.compare([([self.case], [changed])], 0)
        self.compare([([self.case], [changed])], 2, "--control")
        self.compare([([self.case], [changed]), ([self.case], [self.case])], 2)

    def test_stable_requires_release(self):
        result = subprocess.run(["bash", BENCH / "internal/run_header_regression.sh", "--control",
                                 "--profile", "stable", "--build-type", "Debug"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires Release", result.stderr)

    def test_control_needs_independent_measurements(self):
        root = next((ARCHIVE / "apple-m5/internal").glob("*/core_mat_baseline.csv")).parent
        pairs = []
        for suffix in ("", "_s2", "_s3"):
            path = root / f"core_mat{suffix}_baseline.csv"
            pairs.append([path, path])
        self.compare(pairs, 2, "--stable", "--control")
        for pair in pairs:
            pair[1] = self.dir / pair[0].name
            write(pair[1], read(pair[0])[::-1])
        self.compare(pairs, 2, "--stable")

    def test_frozen_p11_replay(self):
        for host, suite, count, failed, repeated, invalid in (
                ("apple-m5", "core_mat", 4296, 475, 0, 0),
                ("apple-m5", "imgproc", 1222, 99, 0, 2),
                ("epyc-9334", "core_mat", 4296, 184, 0, 0),
                ("epyc-9334", "imgproc", 1224, 113, 12, 0)):
            root = next((ARCHIVE / host / "internal").glob("*/core_mat_baseline.csv")).parent
            pairs = []
            for suffix in ("", "_s2", "_s3", "_s4", "_s5", "_s6"):
                pairs.append([root / f"{suite}{suffix}_{side}.csv" for side in ("baseline", "current")])
            result = self.compare(pairs, 2 if invalid else 1, "--stable", suite=suite)
            self.assertEqual((result["compared"], result["failures"], result["repeated"], len(result["errors"])),
                             (count, failed, repeated, invalid))

    def test_retained_requires_checksums_and_exact_spread(self):
        fixture = ARCHIVE / "apple-m5/retained"
        for i in range(1, 4):
            name = f"run-{i}"
            meta = name + ".meta.json"
            (self.dir / meta).write_bytes((fixture / meta).read_bytes())
            rows = read(fixture / (name + ".csv"))
            for r in rows:
                r["note"] += ";checksum=123"
                r["cvh_ms"] = ("1", "1.05", "1.02")[i-1]
            write(self.dir / (name + ".csv"), rows)

        def render(label):
            return subprocess.run([sys.executable, BENCH / "opencv_compare/csv_to_markdown.py",
                                   "--retained-runs", self.dir, "--output", self.dir / (label + ".en.md")],
                                  capture_output=True, text=True)

        self.assertEqual(render("boundary").returncode, 0)
        rows[0]["cvh_ms"] = "1.050001"
        write(self.dir / "run-3.csv", rows)
        self.assertEqual(render("over").returncode, 1)
        self.assertEqual(json.loads((self.dir / "over.meta.json").read_text())["failures"], 1)
        rows[0]["note"] += "9"
        write(self.dir / "run-3.csv", rows)
        self.assertIn("checksum mismatch", render("bad").stderr)
        self.assertFalse((self.dir / "bad.csv").exists())
        rows[0]["note"] = rows[0]["note"][:-1]
        write(self.dir / "run-3.csv", rows)
        for i in range(1, 4):
            path = self.dir / f"run-{i}.csv"
            data = read(path)
            for row in data:
                del row["algorithm_path"]
                row["kernel_route"] = " "
            write(path, data)
        self.assertEqual(render("missing").returncode, 2)
        path.write_text(path.read_text().replace("variant,", "op,", 1))
        self.assertIn("Duplicate column", render("duplicate").stderr)


if __name__ == "__main__":
    unittest.main()
