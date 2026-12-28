#!/usr/bin/env python3
"""Time extraction of trusted source archives through first successful inference input."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

from measure import ENV, SOURCE, compare, digest, inspect_payload, read, reference, write_table

OPTIONS = ["-DBUILD_LIST=core,imgproc", "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_TESTS=OFF",
           "-DBUILD_PERF_TESTS=OFF", "-DBUILD_EXAMPLES=OFF", "-DBUILD_opencv_apps=OFF",
           "-DWITH_IPP=OFF", "-DWITH_OPENCL=OFF", "-DWITH_ADE=OFF", "-DWITH_KLEIDICV=OFF",
           "-DWITH_ITT=OFF", "-DWITH_LAPACK=OFF", "-DENABLE_PRECOMPILED_HEADERS=OFF"]
CONFIG = ["cmake", "-G", "Unix Makefiles", "-DCMAKE_BUILD_TYPE=Release"]


def sample(archive, backend, work, jobs, log):
    source, sdk, app = (work / s for s in ("source", "sdk", "app"))
    source.mkdir()
    row = dict(backend=backend, unpack_ms=0, sdk_configure_ms=0, sdk_build_ms=0)

    def stage(key, *args):
        start = time.perf_counter_ns()
        proc = subprocess.run(args, stdout=subprocess.PIPE if key == "run" else log,
                              stderr=log, check=True, env=ENV)
        row[key + "_ms"] = round((time.perf_counter_ns() - start) / 1e6, 3)
        return proc.stdout

    stage("unpack", "tar", "-xzf", archive, "-C", source, "--strip-components=1")
    if backend == "static":
        stage("sdk_configure", *CONFIG, "-S", source, "-B", sdk, *OPTIONS)
        stage("sdk_build", "cmake", "--build", sdk, "--target", "opencv_imgproc",
              "--parallel", str(jobs))
        consumer = SOURCE
        args = [f"-DOpenCV_DIR={sdk}"]
    else:
        consumer = source / "benchmark/deployment"
        for name in ("CMakeLists.txt", "main.cpp", "preprocess.cpp", "consumer.h"):
            if digest(consumer / name) != digest(SOURCE / name):
                raise ValueError(f"Benchmark inputs differ: {name}")
        args = []
    stage("configure", *CONFIG, "-S", consumer, "-B", app, f"-DBACKEND={backend}", *args)
    stage("build", "cmake", "--build", app, "--target", "preprocess", "--parallel", str(jobs))
    binary = app / "bin/preprocess/preprocess"
    output = stage("run", binary)
    row["total_ms"] = round(sum(v for k, v in row.items() if k.endswith("_ms")), 3)
    row["output_sha256"] = hashlib.sha256(output).hexdigest()
    inspect_payload(binary, backend)
    if backend == "static":
        reference(app, sdk)
    return row, output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cvh", type=Path, required=True)
    p.add_argument("--opencv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    archives = dict(cvh=args.cvh.resolve(), static=args.opencv.resolve())
    meta = dict(platform=platform.platform(), compiler=read(ENV.get("CXX", "c++"), "--version").splitlines()[0],
                cmake=read("cmake", "--version").splitlines()[0], config=CONFIG, opencv=OPTIONS,
                jobs=args.jobs, script_sha256=digest(Path(__file__)),
                archives={k: dict(bytes=v.stat().st_size, sha256=digest(v)) for k, v in archives.items()})
    (args.out / "first-use.json").write_text(json.dumps(meta, indent=2) + "\n")
    rows, outputs = [], {}
    for run in range(1, 4):
        for backend in (["cvh", "static"] if run % 2 else ["static", "cvh"]):
            with tempfile.TemporaryDirectory(dir=args.out) as d, (args.out / "build.log").open("ab") as log:
                row, output = sample(archives[backend], backend, Path(d), args.jobs, log)
            if outputs.setdefault(backend, output) != output:
                raise ValueError("Non-reproducible consumer output")
            rows.append(dict(run=run, **row))
            print(rows[-1], flush=True)
        print("Tensor differences and max error:", compare("preprocess", outputs["cvh"], outputs["static"]), flush=True)
    write_table(args.out / "first-use.csv", rows)


if __name__ == "__main__":
    main()
