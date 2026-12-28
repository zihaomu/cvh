#!/usr/bin/env python3
"""Measure one active preprocessing unit and up to 49 lighter users of its headers."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

from measure import (ENV, SOURCE, TIMER, compare, digest, include_digest, measure, read,
                     reference, write_table)


def configure(build, backend, mode, units, static):
    command = ["cmake", "-S", SOURCE / "scale", "-B", build, "-G", "Unix Makefiles",
               "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER_LAUNCHER=" + ";".join(TIMER),
               f"-DBACKEND={backend}", f"-DMODE={mode}", f"-DUNITS={units}"]
    if backend == "static":
        command.append(f"-DOpenCV_DIR={static}")
    subprocess.run(command, check=True, env=ENV, stdout=subprocess.DEVNULL)


def toolchain(build, backend):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":")[0]] = value
    expected = dict(CMAKE_BUILD_TYPE="Release", CMAKE_CXX_FLAGS="", CMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG",
                    CMAKE_EXE_LINKER_FLAGS="", CMAKE_EXE_LINKER_FLAGS_RELEASE="",
                    CMAKE_CXX_COMPILER_LAUNCHER=";".join(TIMER), CMAKE_GENERATOR="Unix Makefiles")
    if backend == "cvh":
        expected["CVH_ENABLE_OPTIMIZATION"] = "ON"
    for key, value in expected.items():
        if cache.get(key) != value:
            raise ValueError(f"Unexpected {key} in {build}")
    compiler = cache["CMAKE_CXX_COMPILER"]
    if cache.get("CMAKE_TOOLCHAIN_FILE") or any(k.startswith("CMAKE_INTERPROCEDURAL_OPTIMIZATION")
                                              and v not in ("", "OFF", "0") for k, v in cache.items()):
        raise ValueError("Use a native build without LTO")
    return dict(expected, compiler=compiler, version=read(compiler, "--version").splitlines()[0],
                arch=cache.get("CMAKE_OSX_ARCHITECTURES"), sdk=cache.get("CMAKE_OSX_SYSROOT"))


def inputs(builds, static):
    meta = dict(platform=platform.platform(), cmake=read("cmake", "--version").splitlines()[0],
                jobs=1, include_sha256=include_digest(),
                inputs={str(f.relative_to(SOURCE)): digest(f) for f in
                        [Path(__file__).resolve(), SOURCE / "measure.py", SOURCE / "main.cpp",
                         SOURCE / "preprocess.cpp", SOURCE / "consumer.h", *sorted((SOURCE / "scale").glob("*"))]})
    for (_, backend, _), build in builds.items():
        identity = toolchain(build, backend)
        identity.pop("CVH_ENABLE_OPTIMIZATION", None)
        if meta.setdefault("toolchain", identity) != identity:
            raise ValueError("Mixed consumer toolchains")
        if backend == "static":
            sdk = reference(build, static)
            if meta.setdefault("opencv", sdk) != sdk:
                raise ValueError("Mixed static SDKs")
    meta["cvh_optimization"] = "ON"
    return meta


def artifacts(build):
    objs = build / "CMakeFiles/consumer.dir"
    return {p.name: p.stat().st_mtime_ns for p in [build / "consumer", *objs.iterdir()]
            if p.name == "consumer" or p.suffix in (".o", ".pch", ".gch")}


def check_rebuild(before, after, edit):
    changed = {k for k in after if before.get(k) != after[k]}
    expected = {"consumer", edit + ".o"} if edit else set()
    if changed != expected or before.keys() != after.keys():
        raise ValueError(f"Expected {expected}, changed {changed}")


def sample(build, units, mode):
    cmd = ["cmake", "--build", build, "--parallel", "1", "--target"]
    subprocess.run(cmd + ["clean"], check=True, env=ENV, stdout=subprocess.DEVNULL)
    cmd.append("consumer")
    pch = int(mode == "pch")
    ms, peak, _ = measure(cmd, units + pch)
    before = artifacts(build)
    pch_files = [k for k in before if k.endswith((".pch", ".gch"))]
    if len(pch_files) != pch or len(before) != 1 + units + pch:
        raise ValueError(f"Unexpected object or PCH count: {before}")
    output = subprocess.check_output([build / "consumer"], env=ENV)
    row = dict(full_ms=ms, peak_bytes=peak, output_sha256=hashlib.sha256(output).hexdigest())
    start = time.perf_counter_ns()
    subprocess.run(cmd, check=True, env=ENV, stdout=subprocess.DEVNULL)
    row["noop_ms"] = round((time.perf_counter_ns() - start) / 1e6, 3)
    check_rebuild(before, artifacts(build), None)
    for label, edit in (("active", "entry.cpp"), ("leaf", "check_1.cpp")):
        if units == 1 and label == "leaf":
            row["leaf_ms"] = row["leaf_peak_bytes"] = ""
            continue
        time.sleep(1.01)  # Outside the timed interval for whole-second Make.
        (build / edit).touch()
        row[label + "_ms"], row[label + "_peak_bytes"], _ = measure(cmd, 1)
        after = artifacts(build)
        check_rebuild(before, after, edit)
        before = after
        if subprocess.check_output([build / "consumer"], env=ENV) != output:
            raise ValueError("Incremental output changed")
    return row, output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--static", type=Path, required=True)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    configs = [(n, b, m) for n in (1, 10, 50) for b in ("cvh", "static")
               for m in (["plain", "pch", "narrow"] if n > 1 else ["plain", "pch"])]
    outputs, rows = {}, []
    builds = {}
    for n, b, m in configs:
        build = args.build / f"{b}-{m}-{n}"
        builds[n, b, m] = build
        configure(build, b, m, n, args.static.resolve())
    meta = inputs(builds, args.static.resolve())
    (args.out / "scale.json").write_text(json.dumps(meta, indent=2) + "\n")
    for run in range(1, 4):
        order = [*configs[run-1:], *configs[:run-1]]
        if run == 2:
            order.reverse()
        for n, b, m in order:
            row, output = sample(builds[n, b, m], n, m)
            if outputs.setdefault(b, output) != output:
                raise ValueError("Changing the include policy changed the result")
            rows.append(dict(run=run, units=n, backend=b, mode=m, **row))
            print(run, n, b, m, row, flush=True)
        print("Tensor differences and max error:", compare("preprocess", outputs["cvh"], outputs["static"]), flush=True)
    if meta != inputs(builds, args.static.resolve()):
        raise ValueError("Consumer inputs changed during collection")
    write_table(args.out / "scale.csv", rows)


if __name__ == "__main__":
    main()
