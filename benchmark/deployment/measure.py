#!/usr/bin/env python3
"""Compare consumer payloads with prebuilt core/imgproc. Run on macOS or Linux."""
import argparse
import array
import csv
import hashlib
import json
import os
import platform
import re
import shlex
import statistics
import time
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
APPS = {"crop": 1600 * 900 * 3, "preprocess": 224 * 224 * 3 * 4}
BACKENDS = ("cvh", "static", "shared")
TIMER = ["/usr/bin/time"] + (["-l"] if sys.platform == "darwin" else
                              ["-f", "%M maximum resident set size"])
ENV = dict(os.environ, LC_ALL="C", CCACHE_DISABLE="1", OMP_NUM_THREADS="1")


def read(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(build, backend, opencv):
    command = ["cmake", "-G", "Unix Makefiles", "-S", SOURCE, "-B", build,
               "-DCMAKE_BUILD_TYPE=Release", f"-DBACKEND={backend}",
               "-DCMAKE_CXX_COMPILER_LAUNCHER=" + ";".join(TIMER)]
    if opencv:
        command.append(f"-DOpenCV_DIR={opencv.resolve()}")
    subprocess.run(command, check=True, env=ENV)


def reference(build, requested):
    version, *paths = (build / "reference.txt").read_text().splitlines()
    libs = [Path(name).resolve(strict=True) for name in paths]
    if len(libs) != 2 or any(lib.parent != requested.resolve() / "lib" for lib in libs):
        raise ValueError("OpenCV targets are outside the selected package")
    settings = (requested / "modules/core/version_string.inc").read_text()
    summary = [line.strip().strip('"').split("\\n")[0].strip() for line in settings.splitlines()
               if any(k in line for k in ("Version control:", "Baseline:", "To be built:",
                                           "Dispatched code generation:", "Parallel framework:"))]
    return {"version": version, "settings": summary,
            "targets": {p.name: digest(p) for p in libs}}


def toolchain(build):
    commands = json.loads((build / "compile_commands.json").read_text())
    identities = set()
    for entry in commands:
        tokens = iter(shlex.split(entry["command"]))
        compiler = next(tokens)
        flags = []
        for token in tokens:
            if token in ("-isystem", "-o", "-c", "-I"):
                next(tokens)
            elif not token.startswith("-I") and token != "-DUSE_CVH":
                flags.append(token)
        if any(flag.startswith("-flto") for flag in flags):
            raise ValueError("LTO is outside this comparison")
        identities.add((compiler, tuple(flags)))
    if len(identities) != 1 or len(commands) != 4:
        raise ValueError("Unexpected consumer compile flags or sources")
    compiler, flags = identities.pop()
    return compiler, flags


def include_digest():
    root = SOURCE.parents[1] / "include"
    result = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result.update(f"{digest(path)}  {path.relative_to(root)}\n".encode())
    return result.hexdigest()


def dependencies(binary):
    """Only accept the bundled OpenCV SONAMEs and OS libraries."""
    local, system = set(), set()
    if sys.platform == "darwin":
        for target in binary.parent.iterdir():
            if target == binary:
                paths = read("otool", "-l", target)
                if "path @loader_path (" not in paths:
                    raise ValueError("Missing loader-relative search path")
            for line in read("otool", "-L", target).splitlines()[1:]:
                name = line.strip().split(" (compatibility")[0]
                if name.startswith(("/usr/lib/", "/System/Library/")):
                    system.add(Path(name).name)
                elif name.startswith("@rpath/libopencv_"):
                    local.add(Path(name).name)
                else:
                    raise ValueError(f"Unaccounted dependency {name}")
    else:
        for line in read("ldd", binary).splitlines():
            if "linux-vdso" in line:
                continue
            path = Path(line.split(" => ")[-1].split(" (0x")[0].strip()).resolve()
            if path.parent == binary.parent and path.name.startswith("libopencv_"):
                local.add(path.name)
            elif str(path).startswith(("/lib/", "/usr/lib/", "/lib64/", "/usr/lib64/")):
                if path.name.startswith("libopencv_"):
                    raise ValueError(f"External OpenCV dependency {path}")
                system.add(path.name)
            else:
                raise ValueError(f"Unaccounted dependency {line}")
    return local, system


def inspect_payload(binary, backend):
    files = {p.name: p for p in binary.parent.iterdir()}
    local, system = dependencies(binary)
    expected = {"core"} if binary.name == "crop" else {"core", "imgproc"}
    if backend != "shared":
        expected = set()
    modules = {name.split(".")[0][len("libopencv_"):] for name in local}
    if modules != expected or set(files) != local | {binary.name}:
        raise ValueError(f"Unexpected deployment for {binary}: {files}, {local}")
    return {"executable_bytes": binary.stat().st_size,
            "deployed_bytes": sum(p.stat().st_size for p in files.values()),
            "files": {n: {"bytes": p.stat().st_size, "sha256": digest(p)}
                      for n, p in sorted(files.items())},
            "system_libraries": sorted(system)}


def compare(app, reference, output):
    if len(reference) != APPS[app] or len(output) != APPS[app]:
        raise ValueError("Unexpected output length")
    if app == "crop":
        if reference != output:
            raise ValueError("ROI output changed")
        return 0, 0

    # Invert the exact FP32 encoding. The existing U8 linear resize contract
    # permits one byte level. Do not round arbitrary float outputs into range.
    codes = {v: i for i, v in enumerate(array.array("f", [i / 255 for i in range(256)]))}
    left, right = (array.array("f", data) for data in (reference, output))
    try:
        errors = [abs(codes[a] - codes[b]) for a, b in zip(left, right)]
    except KeyError as exc:
        raise ValueError("Expected a normalized U8 value") from exc
    if max(errors) > 1:
        raise ValueError("Exceeded the upstream linear resize tolerance")
    return len(errors) - errors.count(0), max(errors)


def write_table(dest, rows):
    with dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure(cmd, processes, *, runtime=False):
    start = time.perf_counter_ns()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    rss = re.findall(rb"^\s*(\d+)\s+maximum resident set size\s*$", proc.stderr, re.M)
    if len(rss) != processes or min(map(int, rss)) <= 0:
        raise ValueError(f"Expected {processes} RSS readings, got {rss}: {proc.stderr!r}")
    unit = 1 if sys.platform == "darwin" else 1024
    return round(elapsed_ms, 3), unit * max(map(int, rss)), proc.stdout if runtime else None


def sample(build, app, baseline):
    command = ["cmake", "--build", build, "--parallel", "1", "--target"]
    subprocess.run(command + ["clean"], env=ENV, check=True, stdout=subprocess.DEVNULL)
    full, full_rss, _ = measure(command + [app], 2)
    binary = build / "bin" / app / app
    # Older make compares whole seconds. Cross the timestamp boundary
    # outside the timed interval so an incremental build cannot be a no-op.
    time.sleep(1.01)
    (build / (app + ".cpp")).touch()
    incremental, inc_rss, _ = measure(command + [app], 1)
    _, run_rss, result = measure(TIMER + [binary], 1, runtime=True)
    if result != baseline:
        raise ValueError(f"Output changed after rebuild: {binary}")
    return dict(full_ms=full, full_compiler_rss_bytes=full_rss,
                incremental_ms=incremental, incremental_compiler_rss_bytes=inc_rss,
                runtime_rss_bytes=run_rss)


def sample_costs(args, outputs):
    records = []
    for i in range(args.rounds):
        for app in APPS:
            for backend in BACKENDS[i % 3:] + BACKENDS[:i % 3]:
                print(f"Sample {i + 1} {app}/{backend}", flush=True)
                costs = sample(args.build.resolve() / backend, app, outputs[app, backend])
                records.append(dict(app=app, backend=backend, round=i + 1, **costs))
    write_table(args.out / "samples.csv", records)
    metrics = list(records[0])[3:]
    medians = []
    for app in APPS:
        for backend in BACKENDS:
            group = [r for r in records if (r["app"], r["backend"]) == (app, backend)]
            values = {k: statistics.median(r[k] for r in group) for k in metrics}
            medians.append(dict(app=app, backend=backend, **values))
    write_table(args.out / "medians.csv", medians)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["static", "shared", "build", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 3 or args.rounds % 3:
        parser.error("Use a positive multiple of three rounds for balanced order")
    if not Path(TIMER[0]).is_file():
        parser.error("Install /usr/bin/time (GNU time on Linux)")
    if any(os.getenv(v) for v in ("LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH",
                                  "DYLD_INSERT_LIBRARIES")):
        parser.error("Clear loader overrides first")
    if os.environ.get("CXXFLAGS") or os.environ.get("LDFLAGS"):
        parser.error("Unset CXXFLAGS and LDFLAGS for a standard Release build")
    args.out.mkdir(parents=True, exist_ok=False)
    cpu = read("sysctl", "-n", "machdep.cpu.brand_string") if sys.platform == "darwin" else next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")), "unknown")
    meta = {"cpu": cpu, "rounds": args.rounds, "build_type": "Release", "jobs": 1,
            "system": platform.system(), "arch": platform.machine(),
            "headers_sha256": include_digest(),
            "cmake": read("cmake", "--version").splitlines()[0],
            "inputs": {p.name: digest(p) for p in sorted(SOURCE.iterdir())
                       if p.suffix in (".cpp", ".h", ".py", ".txt")},
            "packages": {}, "opencv": {}}
    rows, outputs, payloads = [], {}, {}
    identity = None
    for backend in BACKENDS:
        build = args.build.resolve() / backend
        opencv = getattr(args, backend, None)
        configure(build, backend, opencv)
        cache = (build / "CMakeCache.txt").read_text()
        for flag in ("CMAKE_BUILD_TYPE:STRING=Release", "CMAKE_CXX_FLAGS:STRING=",
                     "CMAKE_CXX_FLAGS_RELEASE:STRING=-O3 -DNDEBUG",
                     "CMAKE_EXE_LINKER_FLAGS:STRING=", "CMAKE_EXE_LINKER_FLAGS_RELEASE:STRING="):
            if flag not in cache.splitlines():
                raise ValueError(f"Expected {flag} in {build}")
        if backend == "cvh" and "CVH_ENABLE_OPTIMIZATION:BOOL=ON" not in cache.splitlines():
            raise ValueError("Use the default optimized headers")
        current = toolchain(build)
        if identity and identity != current:
            raise ValueError("Compiler or flags differ across consumers")
        identity = current
        meta["compiler"] = read(identity[0], "--version").splitlines()[0]
        meta["flags"] = list(identity[1])
        if opencv:
            meta["opencv"][backend] = reference(build, opencv)
            if meta["opencv"][backend]["version"] != meta["opencv"]["static"]["version"]:
                raise ValueError("OpenCV versions differ")
        for app, size in APPS.items():
            subprocess.run(["cmake", "--build", build, "--target", app, "--parallel", "1"], check=True)
            binary = build / "bin" / app / app
            payload = inspect_payload(binary, backend)
            result = subprocess.check_output([binary], env=ENV)
            payloads[app, backend] = result
            baseline = outputs.setdefault(app, result)
            changes, error = compare(app, baseline, result)
            meta["packages"][f"{backend}/{app}"] = payload
            rows.append(dict(app=app, backend=backend, executable_bytes=payload["executable_bytes"],
                             deployed_bytes=payload["deployed_bytes"], output_bytes=size,
                             exact=result == baseline, different_values=changes, max_u8_error=error,
                             output_sha256=hashlib.sha256(result).hexdigest()))
    sample_costs(args, payloads)
    # A clean of the other target can remove this one. Leave both apps runnable.
    for backend in BACKENDS:
        build = args.build.resolve() / backend
        subprocess.run(["cmake", "--build", build, "--parallel", "1"], env=ENV, check=True)
        for app in APPS:
            binary = build / "bin" / app / app
            check = inspect_payload(binary, backend)
            if (check != meta["packages"][f"{backend}/{app}"]
                    or subprocess.check_output([binary], env=ENV) != payloads[app, backend]):
                raise ValueError("Inconsistent rebuilt payload")
    if include_digest() != meta["headers_sha256"]:
        raise ValueError("Header inputs changed during measurement")
    for backend in ("static", "shared"):
        if reference(args.build.resolve() / backend, getattr(args, backend)) != meta["opencv"][backend]:
            raise ValueError("OpenCV inputs changed during measurement")
    write_table(args.out / "deployment.csv", rows)
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
