#!/usr/bin/env python3
"""Compare consumer payloads with prebuilt core/imgproc. Run on macOS or Linux."""
import argparse
import array
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
APPS = {"crop": 1600 * 900 * 3, "preprocess": 224 * 224 * 3 * 4}
BACKENDS = ("cvh", "static", "shared")


def read(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(build, backend, opencv):
    command = ["cmake", "-G", "Unix Makefiles", "-S", SOURCE, "-B", build,
               "-DCMAKE_BUILD_TYPE=Release", f"-DBACKEND={backend}"]
    if opencv:
        command.append(f"-DOpenCV_DIR={opencv.resolve()}")
    subprocess.run(command, check=True)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["static", "shared", "build", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if any(os.getenv(v) for v in ("LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH",
                                  "DYLD_INSERT_LIBRARIES")):
        parser.error("Clear loader overrides first")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {"system": platform.system(), "arch": platform.machine(),
            "compiler": read(os.environ.get("CXX", "c++"), "--version").splitlines()[0],
            "cmake": read("cmake", "--version").splitlines()[0],
            "inputs": {p.name: digest(p) for p in sorted(SOURCE.iterdir())
                       if p.suffix in (".cpp", ".h", ".py", ".txt")},
            "packages": {}, "opencv": {}}
    rows, outputs = [], {}
    for backend in BACKENDS:
        build = args.build.resolve() / backend
        opencv = getattr(args, backend, None)
        configure(build, backend, opencv)
        if opencv:
            meta["opencv"][backend] = {p.name: digest(p) for p in
                sorted((opencv / "lib").glob("libopencv_*")) if p.is_file() and not p.is_symlink()}
        for app, size in APPS.items():
            subprocess.run(["cmake", "--build", build, "--target", app, "--parallel", "1"], check=True)
            binary = build / "bin" / app / app
            payload = inspect_payload(binary, backend)
            result = subprocess.check_output([binary])
            baseline = outputs.setdefault(app, result)
            changes, error = compare(app, baseline, result)
            meta["packages"][f"{backend}/{app}"] = payload
            rows.append(dict(app=app, backend=backend, executable_bytes=payload["executable_bytes"],
                             deployed_bytes=payload["deployed_bytes"], output_bytes=size,
                             exact=result == baseline, different_values=changes, max_u8_error=error,
                             output_sha256=hashlib.sha256(result).hexdigest()))
    write_table(args.out / "deployment.csv", rows)
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
