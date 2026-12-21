"""Regression checks for the internal v2 CSV reporter and P8 evidence."""
import argparse
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark/common"))
import benchmark_report as report


ROW = dict(schema_version="2", mode="internal", suite="core_mat", module="core",
           op="MAT_CREATE", variant="reuse_same_shape", depth="CV_8U", channels="1",
           layout="none", shape="32x32C1", elements="1024", pixels="1024",
           implementation="cvh_headers", dispatch_path="header_only", allocation_mode="reuse",
           warmup="2", iters="20", repeats="5", threads="1", median_ms="1", checksum="0", status="OK")


class InternalReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = argparse.Namespace(
            suite="core_mat", max_slowdown="0.08", baseline=self.root / "baseline.csv",
            current=self.root / "current.csv", output_json=self.root / "summary.json",
            output_md=self.root / "report.md", p8_stable=False, reference_prefix="",
            revisions=("aaa", "bbb"))

    @staticmethod
    def write(path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ROW)
            writer.writeheader()
            writer.writerows(rows)

    def compare(self, expected, left=None, right=None):
        if left is not None:
            self.write(self.args.baseline, left)
        if right is not None:
            self.write(self.args.current, right)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = report.compare_internal(self.args)
        result = json.loads(self.args.output_json.read_text())
        self.assertEqual(code, expected, result["validation"]["errors"][:2])
        self.assertEqual(code, result["exit_code"])
        if self.args.output_md:
            self.assertIn(f"Gate exit code: `{code}`", self.args.output_md.read_text())
        return result

    def test_gaussian_display_retains_historical_key(self):
        self.args.suite = "imgproc"
        row = dict(ROW, suite="imgproc", module="imgproc", op="GAUSSIANBLUR",
                   variant="3x3_U8C3", channels="3", shape="640x480", layout="continuous")
        result = self.compare(1, [row], [dict(row, median_ms="1.1")])
        self.assertIn("5×5 Gaussian", self.args.output_md.read_text())
        self.assertIn("variant=3x3_U8C3", result["top_regressions"][0]["case"])
        self.assertEqual(result["exact"]["failures"], 1)

    def test_threshold_and_exact_replay(self):
        for a, b, old, exact in [
            ("1", "1.0799", 0, 0), ("1", "1.0800", 1, 0), ("1", "1.0801", 1, 1),
            ("0.000050", "0.000054", 0, 0), ("0.000075", "0.000081", 1, 0),
            ("5e-5", "0.000054000000000000000000000000001", 0, 1),
        ]:
            with self.subTest(a=a, b=b):
                out = self.compare(old, [dict(ROW, median_ms=a)], [dict(ROW, median_ms=b)])
                self.assertEqual(out["legacy_exit_code"], old)
                self.assertEqual(out["exact"]["failures"], exact)
                self.assertEqual(len(out["exact"]["differences"]), int(old != exact))
                self.assertEqual(out["validation"]["errors"], [])
        self.args.max_slowdown = "0.125"
        self.assertEqual(self.compare(0, [ROW], [dict(ROW, median_ms="1.125")])["exact"]["failures"], 0)

    def test_invalid_timing_never_contributes_a_ratio(self):
        for value in ("", "0", "-1", "bad", "NaN", "inf", "-Infinity", "1e-400", "1e400"):
            for side in (0, 1):
                with self.subTest(value=value, side=side):
                    pair = [[ROW], [ROW]]
                    pair[side] = [dict(ROW, median_ms=value)]
                    out = self.compare(1, *pair)
                    self.assertEqual(out["validation"]["status"], "invalid")
                    self.assertEqual(out["exact"]["compared"], 0)
                    self.assertFalse(out["top_regressions"])

    def test_bad_schema_and_empty_comparisons(self):
        for rows in ([], [ROW, ROW], [dict(ROW, schema_version="1")], [dict(ROW, mode="compare")],
                     [dict(ROW, suite="imgproc")], [dict(ROW, implementation="scalar_fallback")],
                     [dict(ROW, status="UNSUPPORTED")], [dict(ROW, status="FAILED")]):
            with self.subTest(rows=rows):
                self.assertEqual(self.compare(2, rows, rows)["validation"]["status"], "invalid")
        self.args.baseline.write_text("suite,suite\n1,2\n")
        self.assertIn("duplicate", self.compare(2, None, [ROW])["schema_error"])
        self.args.baseline.write_text("x,y\n1,2,3\n")
        self.assertIn("malformed", self.compare(2)["schema_error"])
        self.assertEqual(self.compare(2, [ROW], [dict(ROW, shape="64x64C1")])["missing"], 1)

    def test_inventory_and_status_checked_before_filtering(self):
        extra = dict(ROW, variant="extra")
        unsupported = dict(extra, status="UNSUPPORTED", median_ms="0")
        self.compare(0, [ROW, unsupported], [unsupported, ROW])
        self.compare(0, [ROW, dict(ROW, implementation="opencv_ui_fastpath")], [ROW])
        self.compare(1, [ROW, unsupported], [ROW])
        self.compare(1, [ROW, unsupported], [ROW, extra])
        self.assertEqual(self.compare(1, [ROW], [ROW, extra])["legacy_exit_code"], 0)
        self.assertEqual(self.compare(1, [ROW, extra], [ROW])["legacy_exit_code"], 1)
        self.args.p8_stable = True
        self.assertIn("inventory mismatch", self.compare(1, [ROW], [ROW])["validation"]["errors"][0])

    def test_sampling_and_result_contract(self):
        for field in ("threads", "warmup", "iters", "repeats", "pixels", "elements"):
            with self.subTest(field=field):
                self.assertIn(field, self.compare(1, [ROW], [dict(ROW, **{field: "3"})])["validation"]["errors"][0])
        for field, value in (("checksum", ""), ("checksum", "NaN"), ("dispatch_path", ""),
                             ("iters", "0"), ("threads", "-1"), ("repeats", "unknown")):
            bad = dict(ROW, **{field: value})
            self.compare(1, [bad], [bad])
        zero = dict(ROW, warmup="0", checksum="0")
        self.compare(0, [zero], [zero])
        changed = dict(ROW, checksum="1", dispatch_path="opencv_ui")
        out = self.compare(1, [ROW], [changed])
        self.assertEqual(out["failures"], 0)
        self.assertEqual(out["validation"]["checksum_changes"][0]["baseline"], "0")
        self.assertEqual(out["validation"]["dispatch_changes"][0]["current"], "opencv_ui")
        self.compare(0, [ROW], [dict(ROW, dispatch_path="opencv_ui")])
        self.args.revisions = ("aaa", "aaa")
        self.assertEqual(self.compare(1, [ROW], [changed])["validation"]["status"], "invalid")

    def test_same_side_drift(self):
        self.args.reference_prefix = self.root / "first"
        for side in ("baseline", "current"):
            self.write(self.root / f"first_{side}.csv", [ROW])
        for field, value in (("checksum", "42"), ("dispatch_path", "scalar"), ("iters", "5")):
            changed = dict(ROW, **{field: value})
            out = self.compare(1, [changed], [changed])
            self.assertEqual(len(out["validation"]["errors"]), 2)
            self.assertIn(field, out["validation"]["errors"][0])

    def test_cli_first_session_and_follow_up(self):
        for side in ("baseline", "current"):
            self.write(self.root / f"first_{side}.csv", [ROW])
        cmd = [sys.executable, "-B", report.__file__, "internal", "--suite", "core_mat",
               "--baseline", self.root / "first_baseline.csv", "--current", self.root / "first_current.csv",
               "--output-json", self.args.output_json, "--output-md", self.args.output_md,
               "--revisions", "aaa", "bbb"]
        for flags in ([], ["--reference-prefix", self.root / "first"]):
            result = subprocess.run(cmd + flags, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            validation = json.loads(self.args.output_json.read_text())["validation"]
            self.assertEqual(validation["reference_prefix"], str(flags[-1]) if flags else "")
        result = subprocess.run(cmd + ["--p8-stable"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("inventory mismatch", self.args.output_md.read_text())

    def test_cli_rejects_bad_limit_and_write_failure(self):
        self.write(self.args.baseline, [ROW])
        cmd = [sys.executable, "-B", report.__file__, "internal", "--suite", "core_mat",
               "--baseline", self.args.baseline, "--current", self.args.baseline]
        for value in ("-0.1", "NaN", "inf", "1e9999", "invalid"):
            self.assertEqual(subprocess.run(cmd + ["--max-slowdown", value], capture_output=True).returncode, 2)
        self.assertEqual(subprocess.run(cmd + ["--output-json", self.root], capture_output=True).returncode, 2)

    def test_p8_archived_pairs(self):
        self.args.output_md = None
        self.args.p8_stable = True
        differences = []
        count = blocked = invalid = 0
        for tag in ("f32", "rows", "squares", "arm64"):
            root = ROOT / "benchmark/opencv_compare/results" / f"2026-12-15-p8-{tag}"
            for location in ("apple-m5/internal", "apple-m5/extra/reverse-order", "linux-x86-64/internal"):
                for path in sorted((root / location).glob("*_summary.json")):
                    with self.subTest(path=path):
                        old = json.loads(path.read_text())
                        self.args.suite = old["suite"]
                        self.args.reference_prefix = path.parent / old["suite"]
                        self.args.baseline = path.parent / Path(old["baseline"]).name
                        self.args.current = path.parent / Path(old["current"]).name
                        out = self.compare(1)
                        for key in ("compared", "failures", "missing", "added", "max_slowdown",
                                    "top_regressions", "min_speedup", "max_speedup"):
                            self.assertEqual(out[key], old[key], key)
                        self.assertTrue(math.isclose(out["geomean_speedup"], old["geomean_speedup"], rel_tol=1e-13))
                        self.assertEqual(out["legacy_exit_code"], int(bool(old["failures"] or old["missing"])))
                        count += 1
                        blocked += out["legacy_exit_code"]
                        for error in out["validation"]["errors"]:
                            self.assertIn("IS_CONTOUR_CONVEX", error)
                            self.assertIn("invalid median_ms", error)
                            invalid += 1
                        for delta in out["exact"]["differences"]:
                            differences.append((tag, path.stem, delta["key"][2]))
                            self.assertTrue(delta["legacy_failed"])
                            self.assertFalse(delta["exact_failed"])
        self.assertEqual((count, blocked, invalid), (72, 70, 9))
        self.assertEqual(differences, [("f32", "core_mat_s3_summary", "MAT_CLONE"),
                                       ("rows", "core_mat_s3_summary", "MIN_MAX_IDX"),
                                       ("arm64", "core_mat_s2_summary", "VCONCAT")])


if __name__ == "__main__":
    unittest.main()
