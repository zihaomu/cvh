"""Regression tests for layout attribution and the unchanged per-pair gate."""

import csv
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "internal"))
import attribution
import gcc_layout as layout
import merge_review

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


class AttributionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def unpack(self, host, *folders):
        src = BENCH / "opencv_compare/results/2026-12-26-p11-f32-swap-isolation" / host
        for folder in folders:
            with zipfile.ZipFile(src / (folder + ".zip")) as archive:
                archive.extractall(self.work)

    def replay(self, driver, expected, *options):
        dest = self.work / "diagnosis.json"
        result = subprocess.run([sys.executable, "-B", attribution.__file__, "--driver", driver,
                                 "--runs", self.work / driver, "--output", dest, *options],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        if expected == 2:
            self.assertFalse(dest.exists())
            return result.stderr
        return json.loads(dest.read_text())

    def test_exact_boundary_and_independent_signals(self):
        same = [Fraction(1)] * 6
        boundary = [Fraction("1.08")] * 6
        slow = [Fraction("1.080000000000000001")] * 6
        row = attribution.signals(boundary, same)
        self.assertFalse(row["failed_pairs"])
        self.assertIsNone(row["operator_candidate"])
        self.assertIsNone(row["layout_sensitive"])
        row = attribution.signals(slow, same, ([same] * 4, [slow] * 4))
        self.assertTrue(row["operator_candidate"])
        self.assertEqual(row["layout_misses"], 24)
        self.assertFalse(row["layout_sensitive"])
        row = attribution.signals(slow, slow, ([same] * 4, [slow] * 4))
        self.assertEqual(row["control_failures"], [1, 2, 3, 4, 5, 6])
        self.assertFalse(row["operator_candidate"])
        row = attribution.signals(slow, same, ([same] * 4, [same, slow, same, slow]))
        self.assertTrue(row["layout_sensitive"])
        self.assertFalse(row["operator_candidate"])
        self.assertEqual(row["layout_misses"], 12)

    def test_preserve_m5_gate_and_machine_scatter(self):
        self.unpack("apple-m5", "internal")
        result = self.replay("internal", 1)
        self.assertEqual((result["failures"], result["control_failures"]), (121, 256))
        self.assertEqual(result["unstable_control_pairs"], [5])
        self.assertEqual(result["pairs"][4]["c"]["failures"], 102)
        self.assertEqual(sum(len(r["machine_overlap"]) for r in result["cases"]), 22)
        self.assertIsNone(result["layout_failures"])
        self.assertIsNone(result["pairs"][4]["usage"])

    def test_off_cpu_is_supporting_evidence_only(self):
        self.unpack("epyc-9334", "full")
        file = self.work / "full/timing.json"
        meta = json.loads(file.read_text())
        meta["usage"] = True
        for run in meta["runs"]:
            run.update(cpu_ns=100, wall_ns=108, involuntary=1)
            if run["file"] == "s2b.csv":
                run.update(wall_ns=109)
            if run["file"] == "s3a.csv":
                run.update(wall_ns=150, involuntary=0)
        for value in (True, 0, -1):
            meta["runs"][0]["cpu_ns"] = value
            file.write_text(json.dumps(meta))
            self.replay("full", 2)
        meta["runs"][0]["cpu_ns"] = 100
        file.write_text(json.dumps(meta))
        report = self.replay("full", 1)
        self.assertEqual((report["failures"], report["control_failures"]), (108, 71))
        mean, = (r for r in report["cases"] if "op=ADAPTIVE_THRESHOLD" in r["case"])
        self.assertEqual(mean["machine_overlap"], [2])
        self.assertEqual(len(mean["failed_pairs"]), 6)

    def test_core_control_failure_cannot_pass(self):
        # Exercise collection and replay using the complete Core inventory.
        source = BENCH / "opencv_compare/results/2026-12-25-p11-regressions/epyc-9334/internal"
        with next(source.glob("*/core_mat_baseline.csv")).open() as f:
            rows = list(csv.DictReader(f))
        builds = [self.work / r for r in "ab"]
        for directory in builds:
            directory.mkdir()
            (directory / "CMakeCache.txt").write_text(
                "CMAKE_BUILD_TYPE:STRING=Release\nCVH_ENABLE_OPTIMIZATION:BOOL=ON\nCVH_BUILD_BENCHMARKS:BOOL=ON\n")
            (directory / "cvh_benchmark_core_mat_header").write_text(directory.name)

        def collect(command, **kwargs):
            path = command[-1]
            role = path.stem[-1]
            self.assertEqual(command[0].parent.name, "a" if role == "c" else role)
            rows[0]["median_ms"] = "1.09" if role == "c" else "1.08" if role == "b" else "1"
            rows[1]["median_ms"] = "1.00" + path.stem[1] + str("abc".index(role))
            with path.open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        counters = [mock.Mock(ru_utime=i, ru_stime=0, ru_nivcsw=i) for i in range(36)]
        with mock.patch.object(subprocess, "run", collect), mock.patch("resource.getrusage", side_effect=counters):
            attribution.measure(builds, "core_mat", "auto", self.work / "core_mat")
        report = self.replay("core_mat", 1)
        self.assertEqual(report["pairs"][0]["usage"]["a"]["cpu_ns"], 10**9)
        self.assertEqual((report["compared"], report["candidate_exit"], report["control_failures"]),
                         (4296, 0, 6))

    def test_anchor_by_binary_and_cpu(self):
        self.unpack("epyc-9334", "full", "layout")
        raw = self.work / "raw"
        with self.assertRaisesRegex(ValueError, "Route"):
            layout.analyze(raw, "full", self.work / "strict")
        timing = self.work / "full/timing.json"
        meta = json.loads(timing.read_text())
        for change in ({"cpu": "24"}, {"binary_sha256": dict(meta["binary_sha256"], b="f" * 64)}):
            timing.write_text(json.dumps(dict(meta, **change)))
            self.assertIn("does not match", self.replay("full", 2, "--layout", raw))
        timing.write_text(json.dumps(meta))
        report = self.replay("full", 1, "--layout", raw)
        self.assertEqual((report["failures"], report["control_failures"], report["layout_failures"]),
                         (108, 71, 301))
        swap, = (r for r in report["cases"] if r["changed_route"])
        self.assertEqual((swap["baseline"]["dispatch_path"], swap["current"]["dispatch_path"]),
                         ("scalar", "avx2"))
        mean, = (r for r in report["cases"] if "op=ADAPTIVE_THRESHOLD" in r["case"])
        self.assertTrue(mean["layout_sensitive"])
        self.assertFalse(mean["operator_candidate"])
        self.assertEqual((len(mean["failed_pairs"]), mean["layout_by_pad"]), (6, "6 1 0 0"))

    def unpack_placement(self):
        src = BENCH / "opencv_compare/results/2026-12-26-p11-call-checks"
        for name in ("internal", "layout", "page"):
            with zipfile.ZipFile(src / f"epyc-{name}.zip") as archive:
                archive.extractall(self.work)
        return src, self.work / "raw", self.work / "page"

    def test_placement_replay(self):
        src, raw, page = self.unpack_placement()
        self.assertIn("requires", self.replay("internal", 2, "--placement", page))
        options = ("--layout", raw, "--placement", page)
        report = self.replay("internal", 1, *options)
        review = report.pop("placement_review")
        self.assertIn("variant=SPARSE_8", review["case"])
        self.assertTrue(review["placement_reproduced"])
        self.assertEqual(review["contrasts"]["restored"]["failed_pairs"], [2, 3, 4, 6])
        self.assertAlmostEqual(review["contrasts"]["reversed"]["median"], 0.911814, places=6)
        self.assertEqual(review["matched"]["0x39bf0"]["control_scatter"], [3, 4])
        self.assertEqual((report["candidate_exit"], report["failures"], report["control_failures"],
                          report["layout_failures"]), (1, 48, 41, 183))
        # All original fields and the default replay remain byte-for-byte reproducible.
        original = self.work / "original.json"
        attribution.analyze(self.work / "internal", "internal", raw, original)
        self.assertEqual(json.loads(original.read_text()), report)
        self.assertEqual(layout.digest(original), json.loads((src / "epyc.meta.json").read_text())["joint_sha256"])

    def test_merge_review_keeps_raw_failures_and_checks_repetition(self):
        src, raw, page = self.unpack_placement()
        with zipfile.ZipFile(src.parent / "2026-12-26-p11-attribution/epyc-internal.zip") as archive:
            archive.extractall(self.work / "earlier")
        original, repeat = self.work / "earlier/internal", self.work / "internal"
        target = ["CVTCOLOR/BGR2RGB_F32"]
        result = merge_review.review(original, repeat, target, raw, [page])
        self.assertEqual((result["decision"], result["exit_code"]), ("retest", 1))
        self.assertEqual([(result[k]["failures"], result[k]["control_failures"])
                          for k in ("original", "repeat")], [(22, 35), (48, 41)])
        self.assertEqual(result["original"]["layout_failures"], 183)
        case, = (r for r in result["cases"] if r["placement_reproduced"])
        self.assertIn("variant=SPARSE_8,", case["case"])
        self.assertEqual(case["reason"], "control_loss")
        swap, = (r for r in result["cases"] if r["target"])
        self.assertTrue(swap["repeated_gain"])

        with self.assertRaisesRegex(ValueError, "Reused"):
            merge_review.review(original, original, target)
        with self.assertRaisesRegex(ValueError, "follow"):
            merge_review.review(repeat, original, target)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            merge_review.review(original, repeat, ["CVTCOLOR/missing"])
        stamp = page / "timing.json"
        contents = stamp.read_text()
        overlapping = json.loads(contents)
        first_run = json.loads((original / "timing.json").read_text())["runs"][0]
        delta = datetime.fromisoformat(first_run["utc"]) - datetime.fromisoformat(overlapping["runs"][0]["utc"])
        for run in overlapping["runs"]:
            for field in ("utc", "finish"):
                run[field] = (datetime.fromisoformat(run[field]) + delta).isoformat()
        stamp.write_text(json.dumps(overlapping))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            merge_review.review(original, repeat, target, raw, [page])
        stamp.write_text(contents)
        timing = repeat / "timing.json"
        meta = json.loads(timing.read_text())
        for edit in ({"cpu": "0"}, {"binary_sha256": dict(meta["binary_sha256"], b="a" * 64)}):
            timing.write_text(json.dumps(dict(meta, **edit)))
            with self.assertRaisesRegex(ValueError, "executable, CPU"):
                merge_review.review(original, repeat, target)

        path = repeat / "s1b.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        next(row for row in rows if row["variant"] == "BGR2RGB_F32")["min_ms"] = "999"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        next(run for run in meta["runs"] if run["file"] == path.name)["sha256"] = layout.digest(path)
        timing.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "minimum"):
            merge_review.review(original, repeat, target)

    def test_merge_review_only_covers_confirmed_positions(self):
        same = [Fraction(1)] * 6
        boundary = [Fraction("1.08")] * 6
        slow = [Fraction("1.09")] * 6
        proof = dict(placement_reproduced=True, restored_max="109/100", restored_median="109/100")
        first = attribution.signals(slow, same, ([same] * 4, [slow, same, same, same]))
        second = attribution.signals(boundary, same)
        for row in (first, second):
            row.update(machine_overlap=[], changed_route=False)

        def decision(initial=first, repeat=second, target=False, evidence=proof, observed=(slow, boundary, slow)):
            return merge_review.disposition(initial, repeat, target, True, evidence, observed)[0]

        self.assertEqual(decision(), "manual_review")
        self.assertEqual(decision(target=True), "block")
        self.assertEqual(decision(dict(first, changed_route=True)), "block")
        self.assertEqual(decision(dict(first, evidence="persistent_loss")), "block")
        self.assertEqual(decision(evidence=None), "retest")
        self.assertEqual(decision(evidence=dict(proof, placement_reproduced=False)), "retest")
        self.assertEqual(decision(repeat=dict(second, machine_overlap=[1])), "retest")
        self.assertEqual(decision(repeat=dict(second, control_failures=[1])), "retest")
        self.assertEqual(decision(dict(first, layout_failed_pairs=[[1], [2], [], []])), "retest")
        self.assertEqual(decision(observed=[[slow[0] + Fraction(1, 10**18)] + same[1:]]), "retest")
        outlier = dict(proof, restored_max="201/100")
        self.assertEqual(decision(evidence=outlier, observed=[slow, [Fraction(2)] * 6, slow]), "retest")
        self.assertEqual(decision(initial=second, repeat=dict(second, control_scatter=[2]), target=True), "retest")
        self.assertEqual(decision(initial=second, target=True), "clear")
        self.assertEqual(merge_review.disposition(second, second, True, False, None, []),
                         ("retest", "gain_unconfirmed"))
        self.assertEqual(decision(initial=second, repeat=dict(second, failed_pairs=[6]), target=True), "block")

    def test_single_proven_collateral_case_requires_manual_review(self):
        # Synthetic timings only in the temporary test tree. Use the real inventory,
        # address reversal and schedule to exercise the complete CLI.
        src, raw, page = self.unpack_placement()
        with zipfile.ZipFile(src.parent / "2026-12-26-p11-attribution/epyc-internal.zip") as archive:
            archive.extractall(self.work / "earlier")
        sequence = itertools.count()

        def fixture(path, candidate, original=True, change_kernel=False):
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            tick = next(sequence)
            for row in rows:
                if row["status"] != "OK":
                    continue
                if change_kernel and row["op"] == "BOXFILTER" and "rolling_u16" in row["note"]:
                    row["note"] = row["note"].replace("rolling_u16", "generic_u32")
                micros = 1000
                if candidate and row["variant"] == "BGR2RGB_F32":
                    micros = 600
                if candidate and original and row["op"] == "CONNECTED_COMPONENTS" and row["variant"] == "SPARSE_8":
                    micros = 1085
                row["min_ms"] = row["median_ms"] = f"0.{micros:04d}{tick:04d}"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            return layout.digest(path)

        earlier, later = self.work / "earlier/internal", self.work / "internal"
        for folder in (earlier, later):
            timing = folder / "timing.json"
            series = json.loads(timing.read_text())
            for run in series["runs"]:
                run["sha256"] = fixture(folder / run["file"], run["file"][2] == "b")
            timing.write_text(json.dumps(series))
        log = raw / "sessions.csv"
        with log.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            path = raw / row["role"] / ("L" + row["pad"]) / ("s" + row["session"] + ".csv")
            row["csv_sha256"] = fixture(path, row["role"] == "candidate", row["pad"] == "0")
        with log.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)

        output = self.work / "review.json"
        cli = [sys.executable, "-B", merge_review.__file__, "--runs", earlier, "--repeat", later,
               "--target", "CVTCOLOR/BGR2RGB_F32", "--layout", raw, "--placement", page, "--output", output]
        run = subprocess.run(cli, text=True, capture_output=True)
        self.assertEqual(run.returncode, 1, run.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report["decision"], "manual_review")
        self.assertEqual(report["counts"], {"confirmed_collateral": 1, "within_limit": 203})
        self.assertEqual((report["original"]["failures"], report["repeat"]["failures"],
                          report["original"]["layout_failures"]), (6, 6, 6))
        invalid = self.work / "invalid.json"
        run = subprocess.run([*cli[:-1], invalid, "--placement", page], text=True, capture_output=True)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertFalse(invalid.exists())

        # Both complete series are required even for a clean result.
        def update(folder, change_kernel):
            timing = folder / "timing.json"
            series = json.loads(timing.read_text())
            for run in series["runs"]:
                if run["file"][2] == "b":
                    run["sha256"] = fixture(folder / run["file"], True, False, change_kernel)
            timing.write_text(json.dumps(series))

        target = ["CVTCOLOR/BGR2RGB_F32"]
        for folder in (earlier, later):
            update(folder, False)
        clean = merge_review.review(earlier, later, target)
        self.assertEqual((clean["decision"], clean["exit_code"]), ("clear", 0))

        # A fixed dispatch label can still hide a kernel change.
        update(later, True)
        with self.assertRaisesRegex(ValueError, "route note"):
            merge_review.review(earlier, later, target)
        update(earlier, True)
        changed = merge_review.review(earlier, later, target)
        self.assertEqual(changed["decision"], "block")
        self.assertGreater(changed["counts"]["undeclared_route"], 0)

    def test_invalid_placements(self):
        _, raw, page = self.unpack_placement()
        timing = page / "timing.json"
        original = timing.read_text()
        first = page / "s1a-original.csv"
        csv_text = first.read_text()
        options = ("--layout", raw, "--placement", page)
        for change in ("anchor", "shift", "caller_address", "normalized_sha256", "order",
                       "time", "checksum", "binary", "digest", "reuse", "minimum", "symbol"):
            with self.subTest(change=change):
                m = json.loads(original)
                build, runs = m["binaries"]["a"], m["runs"]
                if change == "anchor":
                    build["suite"]["16"]["binary"] = "a" * 64
                elif change == "order":
                    runs.pop()
                elif change == "time":
                    runs[1]["utc"] = runs[0]["utc"]
                elif change == "symbol":
                    m["symbol"] = m["caller"]
                elif change in ("checksum", "reuse", "minimum"):
                    if change == "reuse":
                        csv_other = (page / runs[2]["file"]).read_text()
                        first.write_text(csv_other + "\n")
                    elif change == "minimum":
                        first.write_text(csv_text.replace("0.100091850", "999"))
                    else:
                        first.write_text(csv_text.replace("6527299891147402883", "0"))
                    runs[0]["sha256"] = layout.digest(first)
                elif change in ("binary", "digest"):
                    runs[0]["sha256" if change == "digest" else change] = "a" * 64
                else:
                    record = build["controlled"]["0x39c60"]
                    record[change] = "a" * 64 if change == "normalized_sha256" else record[change] + 1
                timing.write_text(json.dumps(m))
                self.replay("internal", 2, *options)
                first.write_text(csv_text)

    def test_placement_needs_reversal_and_clean_controls(self):
        pads = list("xyzw")
        t = {(i, p, r): Fraction(110 if p == "y" else 100)
             for i in range(1, 7) for p in ["original", *pads] for r in "abc"}

        def reproduced(eligible=True):
            return attribution.placement_contrasts(t, pads, eligible)["placement_reproduced"]

        self.assertTrue(reproduced())
        self.assertFalse(reproduced(False))
        for role in "bc":
            t[1, "z", role] = Fraction(108)
            self.assertTrue(reproduced())
            t[1, "z", role] += Fraction(1, 10**18)
            self.assertFalse(reproduced())
            t[1, "z", role] = Fraction(100)
        for i in range(1, 7):
            t[i, "x", "b"], t[i, "y", "b"] = Fraction(105), Fraction(115)
        self.assertFalse(reproduced())

    def test_reject_invalid_controls(self):
        self.unpack("epyc-9334", "internal")
        file = self.work / "internal/timing.json"
        meta = json.loads(file.read_text())
        first = meta["runs"][0]
        for change in (dict(load=True), dict(finish=first["utc"]),
                       dict(finish=meta["runs"][-1]["utc"]), dict(finish=None)):
            runs = [dict(first, **change), *meta["runs"][1:]]
            file.write_text(json.dumps(dict(meta, runs=runs)))
            self.replay("internal", 2)
        for change in (dict(cpu="-1"), dict(flags="--profile quick"), dict(order=meta["order"][1:]),
                       dict(binary_sha256=dict(meta["binary_sha256"], c="a" * 64)),
                       dict(runs=meta["runs"][::-1]), dict(runs=meta["runs"][:-1])):
            file.write_text(json.dumps(dict(meta, **change)))
            self.replay("internal", 2)
        file.write_text(json.dumps(meta))
        control = file.parent / "s1c.csv"
        original = control.read_text()
        control.write_text((file.parent / "s1a.csv").read_text())
        self.assertIn("digest", self.replay("internal", 2))
        entry, = (r for r in meta["runs"] if r["file"] == control.name)
        entry["sha256"] = layout.digest(control)
        file.write_text(json.dumps(meta))
        self.assertIn("Reused run", self.replay("internal", 2))
        for field in ("checksum", "dispatch_path"):
            control.write_text(original)
            with control.open() as stream:
                rows = list(csv.DictReader(stream))
            rows[0][field] = "123"
            with control.open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            entry["sha256"] = layout.digest(control)
            file.write_text(json.dumps(meta))
            self.assertIn("changed", self.replay("internal", 2))

    def test_sampling_notes_are_required(self):
        self.unpack("epyc-9334", "full")
        path = self.work / "full/s2c.csv"
        with path.open() as f:
            records = list(csv.reader(f))
        self.assertEqual(records[0][-1], "note")
        with path.open("w") as f:
            csv.writer(f).writerows(row[:-1] for row in records)
        file = path.parent / "timing.json"
        meta = json.loads(file.read_text())
        record, = (r for r in meta["runs"] if r["file"] == path.name)
        record["sha256"] = layout.digest(path)
        file.write_text(json.dumps(meta))
        self.assertIn("columns", self.replay("full", 2))


if __name__ == "__main__":
    unittest.main()
