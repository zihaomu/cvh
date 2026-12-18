import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark/internal"))
import paired
import evidence


class PairedTiming(unittest.TestCase):
    def test_inventory_and_exact_selection(self):
        core = paired.inventory("core_mat")
        image = paired.inventory("imgproc")
        self.assertEqual(len(paired.select(core, [])), 716)
        self.assertEqual(len(paired.select(image, [])), 204)
        self.assertEqual(len(paired.select(image, ["convex"])), 1)
        self.assertEqual(len(paired.select(core, ["reshape"])), 3)
        original = paired.select(core, ["norm", "reshape", "scan", "small", "squares"])
        residual = paired.select(core, ["residual_core_mat"])
        self.assertEqual(len(original), 46)
        self.assertEqual(len(residual), 16)
        self.assertTrue(residual.isdisjoint(original))
        self.assertEqual(len(paired.select(image, ["residual_imgproc"])), 1)
        for groups in (["unknown"], ["convex"], ["convex", "small"]):
            with self.assertRaises(ValueError):
                paired.select(core, groups)

    def test_g17_repeat_regressions(self):
        core = paired.select(paired.inventory("core_mat"), ["g17_core_mat"])
        self.assertEqual(len(core), 5)
        self.assertEqual(sum("|MAT_CREATE|reuse_same_shape|" in k for k in core), 3)
        self.assertEqual(sum("|IN_RANGE|mat_bounds|" in k for k in core), 1)
        self.assertEqual(sum("|GEMM|fp32_pack_b_only_square_128|" in k for k in core), 1)
        self.assertEqual(paired.select(paired.inventory("imgproc"), ["g17_imgproc"]), {
            "imgproc|imgproc|PYR_UP|PRECOMPUTE_GAUSSIAN5_U8C1|CV_8U|1|continuous|640x480|precompute"
        })

    def test_g22_linux_filters(self):
        # The historical C3/C4 keys say 3x3, but the Gaussian call uses 5x5.
        keys = paired.select(paired.inventory("imgproc"), ["g22_filters"])
        self.assertEqual(keys, {
            "imgproc|imgproc|GAUSSIANBLUR|5x5_U8C1|CV_8U|1|continuous|640x480|reuse",
            "imgproc|imgproc|GAUSSIANBLUR|3x3_U8C3|CV_8U|3|continuous|640x480|reuse",
            "imgproc|imgproc|GAUSSIANBLUR|3x3_U8C4|CV_8U|4|continuous|640x480|reuse",
            "imgproc|imgproc|SQR_BOX_FILTER|3x3_U8C1_TO_F64|CV_64F|1|continuous|640x480|reuse",
        })

    def test_layout_is_separate_from_release_inventory(self):
        rows = paired.inventory("layout")
        self.assertEqual(len(rows), 18)
        keys = paired.select(rows, [])
        self.assertEqual(len(keys), 18)
        self.assertTrue(keys.isdisjoint(paired.select(paired.inventory("core_mat"), [])))
        self.assertEqual(sum(r["variant"] == "pointer_assign" for r in rows), 3)
        self.assertEqual({r["variant"] for r in rows if r["shape"] == "32x32C1"},
                         {"prepare", "kernel", "public"})

    def test_frozen_threshold(self):
        self.assertEqual(paired.resize(64, 0), 1024)
        self.assertEqual(paired.resize(64, 2_000_000), 64)
        self.assertEqual(paired.resize(paired.LIMIT, 1), paired.LIMIT)
        self.assertEqual(paired.evaluate([1_000_000], [1_080_000], True)[0], "within")
        self.assertEqual(paired.evaluate([1_000_000], [1_080_001], True)[0], "over")
        self.assertEqual(paired.evaluate([999_999, 2_000_000, 2_000_000], [2_000_000], True)[0], "invalid")
        self.assertEqual(paired.evaluate([0], [2], False)[0], "invalid")

    def test_supplement_limited_to_three_more_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            block = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                evidence.supplement(block)
            for suite in ("core_mat", "imgproc"):
                for session in range(1, 4):
                    path = block / (evidence.prefix(suite, session) + "_summary.json")
                    path.write_text(json.dumps({"exit_code": 0, "top_regressions": [{"slowdown": 0.03}]}))
            self.assertFalse(evidence.supplement(block))
            for code, slowdown in [(1, 0), (0, 0.041)]:
                path.write_text(json.dumps({"exit_code": code, "top_regressions": [{"slowdown": slowdown}]}))
                self.assertTrue(evidence.supplement(block))

    def test_default_release_binary_is_not_a_paired_runner(self):
        rows = paired.inventory("imgproc")
        with tempfile.TemporaryDirectory() as tmp, patch.object(paired.subprocess, "run"), \
                patch.object(paired.report, "read_csv", return_value=rows):
            with self.assertRaisesRegex(ValueError, "build_revision.sh"):
                paired.execute("release", rows, {0: 20}, 5, Path(tmp))

    def test_incomplete_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw"
            for bad in ("", "1 2 3", "0 3", "0 2 -1", "0 2 3\n0 2 3"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    paired.parse_batches(path, [0], 2)

    def test_calibrate_freeze_and_verify_same_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "fixture"
            path.write_text("binary")
            args = argparse.Namespace(output=root / "ok", baseline=path, current=path,
                                      suite="imgproc", groups=["convex"], group_size=0)
            counts = []

            def execute(binary, rows, calls, repeats, folder):
                counts.append((tuple(calls.values()), repeats))
                rows = [r.copy() for r in rows if r["status"] == "OK"]
                if args.output.name == "drift" and len(counts) > 2:
                    rows[0]["checksum"] = "42"
                value = 100_000 if len(counts) == 2 else 2_500_000
                return rows, {i: [value] * repeats for i in calls}

            with patch.object(paired, "execute", execute):
                paired.collect(args)
                self.assertEqual(len(counts), 16)
                self.assertGreater(counts[2][0], counts[0][0])
                self.assertEqual(len(set(counts[4:])), 1)
                self.assertEqual(counts[-1][1], 15)
                with (args.output / "pairs.csv").open() as f:
                    self.assertEqual([r["order"] for r in csv.DictReader(f)], ["AB", "BA"] * 3)
                args.output = root / "drift"
                counts.clear()
                with self.assertRaisesRegex(ValueError, "drift"):
                    paired.collect(args)
                self.assertEqual(json.loads((args.output / "meta.json").read_text())["collection"], "incomplete")


if __name__ == "__main__":
    unittest.main()
