#!/usr/bin/env python3
"""Rank self-contained public includes and trace an optimized consumer separately."""
import argparse
import json
import platform
import random
import re
import statistics
import subprocess
from pathlib import Path

from measure import ENV, SOURCE, TIMER, digest, include_digest, measure, read, write_table

ROOT = SOURCE.parents[1]
FLAGS = ["-std=c++17", "-O3", "-DNDEBUG", "-I", ROOT / "include",
         "-I", ROOT / "include/cvh/3rdparty/opencv_intrin"]


def inventory():
    headers = {"cvh/recipes/model_input.h"}
    for manifest in (ROOT / "test/smoke").glob("*headers/sources.cmake"):
        headers.update(re.findall(r"^\s*include/(cvh\S*\.h)\s*$", manifest.read_text(), re.M))
    if not {"cvh.h", "cvh/cvh.h", "cvh/imgproc/resize.h"} <= headers:
        raise ValueError("Incomplete public header inventory")
    return sorted(headers)


def phases(events):
    # These are inclusive counters. Parsing and instantiation can nest.
    totals = {e["name"][6:]: e["dur"] for e in events if e["name"].startswith("Total ")}
    return {k.replace(" ", "_") + "_ms": totals[k] / 1000 for k in
            ("ExecuteCompiler", "Frontend", "ParseClass", "ParseFunctionDefinition",
             "InstantiateClass", "InstantiateFunction", "Backend", "Optimizer", "CodeGenPasses")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compiler", default="c++")
    p.add_argument("--trace", action="store_true", help="Requires Clang with -ftime-trace")
    a = p.parse_args()
    a.out.mkdir(parents=True)
    cmd = [a.compiler, *FLAGS, "-c"]
    source = a.out / "header.cpp"
    obj = a.out / "header.o"
    samples = []
    names = inventory()
    for run in range(1, 4):
        random.Random(run).shuffle(names)
        for name in names:
            source.write_text(f"#include <{name}>\n")
            ms, rss, _ = measure([*TIMER, *cmd, source, "-o", obj], 1)
            samples.append(dict(header=name, run=run, ms=ms, peak_bytes=rss))
        print(f"Include pass {run}: {len(names)}", flush=True)
    ranks = []
    for name in names:
        values = [s["ms"] for s in samples if s["header"] == name]
        ranks.append(dict(header=name, median_ms=statistics.median(values),
                          min_ms=min(values), max_ms=max(values)))
    write_table(a.out / "headers.csv", samples)
    write_table(a.out / "ranking.csv", sorted(ranks, key=lambda r: -r["median_ms"]))
    if a.trace:
        traces = []
        for run in range(1, 4):
            obj = a.out / f"preprocess-{run}.o"
            subprocess.run([*cmd, "-DUSE_CVH", "-ftime-trace", SOURCE / "preprocess.cpp",
                            "-o", obj], env=ENV, check=True)
            events = json.loads(obj.with_suffix(".json").read_text())["traceEvents"]
            traces.append(dict(run=run, **phases(events)))
        write_table(a.out / "phases.csv", traces)
    meta = dict(compiler=read(a.compiler, "--version").splitlines()[0],
                platform=platform.platform(), flags=[str(x).replace(str(ROOT), ".") for x in FLAGS],
                include_sha256=include_digest(), consumer_sha256=digest(SOURCE / "consumer.h"),
                preprocess_sha256=digest(SOURCE / "preprocess.cpp"), script_sha256=digest(Path(__file__)))
    (a.out / "headers.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
