"""Ensure the Pipeline decision follows the measurements and cache gates."""
import csv
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "scripts/report_pipeline_proof.py"
M5 = ROOT / "benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/apple-m5"


class PipelineReport(unittest.TestCase):
    def replay(self, diagnostic=False, with_cpu_time=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / "build-p8-arm-scan-evidence"
        folder.mkdir()
        inputs = []
        for session in (1, 2, 3):
            name = f"pipeline-{session}.csv"
            inputs.append(str(Path(folder.name) / name))
            shutil.copyfile(M5 / name, folder / name)
            if with_cpu_time:
                with (folder / name).open(newline="") as stream:
                    records = list(csv.DictReader(stream))
                for row in records:
                    row["thread_cpu_samples_ms"] = ";".join(["0.1"] * int(row["repeats"]))
                    row["process_cpu_samples_ms"] = row["thread_cpu_samples_ms"]
                    row["process_cycles_per_frame"] = ";".join(["300000"] * int(row["repeats"]))
                    row["process_instructions_per_frame"] = ";".join(["600000"] * int(row["repeats"]))
                with (folder / name).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            if not diagnostic:
                meta = f"pipeline-{session}.meta.json"
                shutil.copyfile(M5 / meta, folder / meta)
        command = [sys.executable, "-B", str(REPORT), *inputs,
                   "--output-csv", "aggregate.csv", "--output-md", "report.md"]
        if diagnostic:
            command.append("--allow-incomplete-metadata")
        subprocess.run(command, cwd=tmp.name, check=True)
        report = (Path(tmp.name) / "report.md").read_text(encoding="utf-8")
        self.assertEqual("Thread CPU time was recorded" in report, with_cpu_time)
        self.assertEqual("Process counters covered" in report, with_cpu_time)
        return report.split("## Decision\n", 1)[1], Path(tmp.name) / "aggregate.csv"

    def test_fast_predicates_do_not_override_an_unstable_family(self):
        decision, table = self.replay()
        with table.open(newline="") as actual, (M5 / "pipeline-aggregate.csv").open(newline="") as expected:
            self.assertEqual(list(csv.DictReader(actual)), list(csv.DictReader(expected)))
        self.assertIn("PF6 streaming (3.223x", decision)
        self.assertIn("PF1 streaming", decision)
        self.assertIn("hot failed", decision)
        self.assertIn("streaming failed", decision)
        self.assertNotIn("slower", decision)

    def test_incomplete_metadata_cannot_authorize_a_claim(self):
        decision, _ = self.replay(diagnostic=True)
        self.assertIn("diagnostic only", decision)
        self.assertNotIn("PF6 streaming", decision)

    def test_thread_cpu_samples_do_not_override_elapsed_time_gates(self):
        before, table = self.replay(diagnostic=True)
        after, with_cpu = self.replay(diagnostic=True, with_cpu_time=True)
        self.assertEqual(before, after)
        self.assertEqual(table.read_bytes(), with_cpu.read_bytes())

    def test_optional_cpu_samples_must_cover_all_repeats(self):
        recompute = runpy.run_path(str(REPORT))["recompute_row_timing"]
        with (M5 / "pipeline-1.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        count = int(row["repeats"])
        recompute(dict(row, thread_cpu_samples_ms=""))
        for value in ("0.1", "bad", "nan", "inf", "0", "-1"):
            series = value if value == "0.1" else ";".join([value] * count)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "thread_cpu_samples_ms"):
                recompute(dict(row, thread_cpu_samples_ms=series))

    def test_process_counters_must_be_complete_and_paired(self):
        recompute = runpy.run_path(str(REPORT))["recompute_row_timing"]
        with (M5 / "pipeline-1.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        count = int(row["repeats"])
        cpu = [str(i + 1) for i in range(count)]
        row["process_cpu_samples_ms"] = ";".join(cpu)
        with self.assertRaisesRegex(ValueError, "incomplete process counters"):
            recompute(row)
        row["process_cycles_per_frame"] = ";".join(str(int(t) * 3000000) for t in cpu)
        row["process_instructions_per_frame"] = ";".join(["6000000"] * count)
        recompute(row)
        self.assertEqual(row["_cycles_per_ns_cv"], 0)
        self.assertEqual(row["_instructions_cv"], 0)
        self.assertGreater(row["_cpi_cv"], 0.03)
        for bad in ("0", "-1", "nan", "inf", "bad", "1;2"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "process_cycles_per_frame"):
                recompute(dict(row, process_cycles_per_frame=";".join([bad] * count)))


if __name__ == "__main__":
    unittest.main()
