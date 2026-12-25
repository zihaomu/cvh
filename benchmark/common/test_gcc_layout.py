"""Regression tests for layout attribution and the unchanged per-pair gate."""

import csv
from datetime import datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "internal"))
import gcc_layout as layout

PADS = ("0", "16", "32", "64")


def matrix(*values):
    return [[Decimal(value)] * 6 for value in values]


def links():
    return dict(original="0" * 64, objects={"fixture.o": "a" * 64},
                binaries={p: dict(sha256=str(i) * 64, symbols={k: [i * 16, 200] for k in layout.PROBES})
                          for i, p in enumerate(PADS)})


class LayoutTest(unittest.TestCase):
    def test_attribution_does_not_waive_misses(self):
        flat = matrix("1", "1", "1", "1")
        shift = matrix("1.5", "1", "1.5", "1")
        result = layout.classify(shift, shift[::-1])
        self.assertEqual(result["balanced_ratio"], "1.000000")
        self.assertTrue(result["crosses_limit"])
        self.assertEqual(result["misses"], 12)
        self.assertEqual(result["evidence"], "unresolved")
        self.assertEqual(layout.classify(flat, matrix(*["1.08"] * 4))["misses"], 0)
        almost = matrix(*["0.99999999999999999999999999999"] * 4)
        self.assertEqual(layout.classify(almost, matrix(*["1.08"] * 4))["misses"], 24)
        self.assertEqual(layout.classify(matrix(*["1.5"] * 4), flat)["evidence"], "consistent_gain")
        self.assertEqual(layout.classify(flat, matrix(*["1.081"] * 4))["evidence"], "persistent_loss")
        spike = matrix(*["0.75"] * 4)
        spike[0][0] = Decimal("1.080000001")
        self.assertEqual(layout.classify(flat, spike)["evidence"], "unresolved")

    def test_bad_link_evidence(self):
        layout.validate_links(links())
        for field, value in (("original", "f" * 64), ("objects", {})):
            bad = links()
            bad[field] = value
            with self.assertRaises(ValueError):
                layout.validate_links(bad)
        bad = links()
        for binary in bad["binaries"].values():
            binary["symbols"][layout.PROBES[0]][1] = 0
        with self.assertRaises(ValueError):
            layout.validate_links(bad)
        for probe in ([64, 200], [48, 199], [-16, 200]):
            bad = links()
            bad["binaries"]["64"]["symbols"][layout.PROBES[0]] = probe
            with self.assertRaises(ValueError):
                layout.validate_links(bad)

    def test_changed_object_during_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CMakeCache.txt").write_text(
                "CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_GENERATOR:INTERNAL=Unix Makefiles\n"
                "CVH_ENABLE_OPTIMIZATION:BOOL=ON\nCVH_BUILD_BENCHMARKS:BOOL=ON\nCMAKE_CXX_COMPILER:FILEPATH=c++\n")
            folder = root / "CMakeFiles/example.dir"
            folder.mkdir(parents=True)
            (folder / "flags.make").write_text("CXX_FLAGS = -O3 -DNDEBUG -std=c++17\n")
            (folder / "link.txt").write_text("c++ -O3 -DNDEBUG example.o -o example")
            (root / "example").write_bytes(b"L0")
            (root / "example.o").write_bytes(b"old")

            def link(cmd, **kwargs):
                dest = Path(cmd[cmd.index("-o") + 1])
                dest.write_bytes(dest.name.encode())
                if dest.name == "L16":
                    (root / "example.o").write_bytes(b"new")

            def symbols(path):
                return {name: [int(path.name[1:]), 200] for name in layout.PROBES}

            with mock.patch.object(subprocess, "run", link), mock.patch.object(layout, "symbols", symbols), \
                    mock.patch.object(subprocess, "check_output", return_value="x86_64-linux-gnu"):
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    layout.relink(root, root / "bin", "example")

    def test_complete_inventory_and_replay(self):
        root = BENCH / "opencv_compare/results/2026-12-25-p11-regressions/epyc-9334/internal"
        with next(root.glob("*/imgproc_current.csv")).open() as f:
            rows = list(csv.DictReader(f))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            roles = ("baseline", "trial")
            (d / "links.json").write_text(json.dumps({r: links() for r in roles}))
            with (d / "sessions.csv").open("w") as f:
                log = csv.writer(f)
                log.writerow("start_utc cpu load1 session pad role binary_sha256 csv_sha256".split())
                for n, (i, pad, role) in enumerate(layout.schedule(roles, PADS)):
                    path = d / role / ("L" + pad) / f"s{i}.csv"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    rows[0]["median_ms"] = str(1 + Decimal(n) / 1000000)
                    rows[1]["median_ms"] = "1.09" if role == "trial" and pad == "0" else "1"
                    with path.open("w") as out:
                        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
                        writer.writeheader()
                        writer.writerows(rows)
                    stamp = datetime(2026, 1, 1) + timedelta(seconds=n)
                    log.writerow([stamp.isoformat() + "Z", 24, 0, i, pad, role,
                                  links()["binaries"][pad]["sha256"], layout.digest(path)])
            command = [sys.executable, "-B", layout.__file__, "--driver", "internal", "--replay", d, "--output"]
            result = subprocess.run([*command, d / "report"], text=True, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            verdict = json.loads(result.stdout)["trial"]
            self.assertEqual((verdict["comparisons"], verdict["misses"], verdict["repeated_original"],
                              verdict["persistent_loss"]), (4896, 6, 1, 0))
            table = d / "sessions.csv"
            original = table.read_text()
            table.write_text(original.replace("load1", "cpu"))
            with self.assertRaisesRegex(ValueError, "columns"):
                layout.analyze(d, "internal", d / "invalid")
            table.write_text(original)
            path.write_text("")
            result = subprocess.run([*command, d / "invalid"], text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse((d / "invalid").exists())

    def test_full_inventory_and_route(self):
        root = BENCH / "opencv_compare/results/2026-12-25-product-auto/epyc-9334"
        first, times = layout.load_times(root / "run-1.csv", "full", {})
        self.assertEqual(len(times), 369)
        next(iter(first.values()))["kernel_route"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "Route"):
            layout.load_times(root / "run-2.csv", "full", first)


if __name__ == "__main__":
    unittest.main()
