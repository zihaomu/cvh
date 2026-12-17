"""Ensure the Pipeline decision follows the measurements and cache gates."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "scripts/report_pipeline_proof.py"
M5 = ROOT / "benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/apple-m5"


class PipelineReport(unittest.TestCase):
    def replay(self, diagnostic=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / "build-p8-arm-scan-evidence"
        folder.mkdir()
        inputs = []
        for session in (1, 2, 3):
            name = f"pipeline-{session}.csv"
            inputs.append(str(Path(folder.name) / name))
            shutil.copyfile(M5 / name, folder / name)
            if not diagnostic:
                meta = f"pipeline-{session}.meta.json"
                shutil.copyfile(M5 / meta, folder / meta)
        command = [sys.executable, "-B", str(REPORT), *inputs,
                   "--output-csv", "aggregate.csv", "--output-md", "report.md"]
        if diagnostic:
            command.append("--allow-incomplete-metadata")
        subprocess.run(command, cwd=tmp.name, check=True)
        report = (Path(tmp.name) / "report.md").read_text(encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
