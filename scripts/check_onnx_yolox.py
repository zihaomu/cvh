#!/usr/bin/env python3
"""Exercise real YOLOX inference on the pinned dog.jpg and reject a classifier."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def run(*args, failure=None):
    proc = subprocess.run(args, text=True, capture_output=True)
    if failure is None:
        proc.check_returncode()
        return proc.stdout
    if proc.returncode != 1 or failure not in proc.stderr:
        raise ValueError(f"Unexpected error path: {proc.returncode}, {proc.stderr}")


def verify(log):
    expected = {16: (132, 206, 327, 544), 1: (59, 137, 573, 424), 2: (466, 78, 693, 172)}
    lines = log.splitlines()
    if len(lines) != 5 or lines[0] != "verified_input=519168" or lines[-1] != "detections=3":
        raise ValueError(log)
    for row in lines[1:-1]:
        match = re.fullmatch(r"class=(\d+) score=([0-9.]+) xyxy=(\d+),(\d+),(\d+),(\d+)", row)
        if not match or not 0.7 <= float(match[2]) <= 1.:
            raise ValueError(row)
        box = expected.pop(int(match[1]))
        if any(abs(int(value) - ref) > 2 for value, ref in zip(match.groups()[2:], box)):
            raise ValueError(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "image", "classifier", "auto", "scalar"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        rendered = []
        for index, exe in enumerate([args.auto, args.scalar]):
            target = Path(d) / f"result-{index}.png"
            log = run(exe, args.model, args.image, target, "--verify")
            print(log, end="")
            verify(log)
            png = target.read_bytes()
            if (not png.startswith(b"\x89PNG\r\n\x1a\n") or
                    png[16:24] != bytes.fromhex("00000300 00000240")):
                raise ValueError("Expected a 768 by 576 PNG")
            rendered.append(png)
            link = Path(d) / f"output-link-{index}.png"
            link.symlink_to(target)
            run(exe, args.model, args.image, link, failure="separate output PNG")
            run(exe, args.model, target, target, failure="separate output PNG")
            run(exe, args.classifier, args.image, target, failure="Expected YOLOX-Nano")
            run(exe, args.model, Path(d) / "missing.png", target, failure="Cannot decode image")
            run(exe, Path(d) / "missing.onnx", args.image, target, failure="Cannot open model")
            if target.read_bytes() != png:
                raise ValueError("Failed inference replaced the output")
        if rendered[0] != rendered[1]:
            raise ValueError("Auto and scalar annotations differ")


if __name__ == "__main__":
    main()
