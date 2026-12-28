# Cost of a C++17 consumer

See the [Apple M5 and EPYC results](results/2026-12-27/README.md).

Use existing Release builds of the same OpenCV revision, with core and
imgproc built as static archives and shared libraries respectively. Pass
their CMake build directories. Run from the cvh checkout with Python 3.9+
and CMake 3.16+ on macOS or Linux.

```sh
python3 benchmark/deployment/measure.py --static ../opencv/build-slim \
  --shared ../opencv/build-cpu-only --build build-deployment-release \
  --out build-deployment-release/results
```

Reuse the build directory with the same toolchain and packages. Choose
a fresh output path. Each program has two translation units and processes
the same generated 1920×1080 BGR frame on one thread. Crop clones a
non-contiguous ROI. Preprocess resizes to 224×224, swaps to RGB, and
writes planar float32 divided by 255. These are ordinary public API calls.
The shared packing loop is identical. All six executions must succeed.
Each complete output has its own SHA-256 digest. We record byte equality,
the number of differing values and the largest difference from cvh.
The crop must be exact. Preprocessing requires exact normalized U8 values
and uses the existing [U8 linear resize limit](../../test/opencv_contract/opencv_contract_backend.cpp)
of one level before division by 255. A passing resize can change a tensor.
Check model results separately before migrating.

Each `bin/<app>` directory is a standalone runtime payload. Size counts
file lengths, with no compression, post-link stripping or LTO added.
The executable uses a relative search path. We inspect linked dependencies
with otool or ldd and include each required OpenCV shared object once.
OS libraries are listed separately. We exclude debug companions, headers,
toolchains, the model and inference runtime. These figures apply to a new
deployment. If OpenCV already ships with the host application, consider
the executable column separately. Different applications may use more
modules, and their costs will differ.

## Build cost and memory

Use a dedicated `--build` tree. The runner cleans its private consumer
targets between rounds. It never cleans or rebuilds either OpenCV package.
Install GNU time at `/usr/bin/time` on Linux. macOS uses the system time
utility. The default `--rounds 3` rotates the backend order for each app.
Use a multiple of three to extend the run.

- Build with C++17, Release, `-O3 -DNDEBUG` and one job. Configure once,
  prebuild, inspect and verify each package. Then remove the consumer
  objects and time both compilations and the link. A warm OS filesystem
  cache is allowed. SDK preparation and CMake configuration are excluded.
- Wait one second outside the timed interval for Make versions with
  whole-second timestamps. Touch the private copy of the operation source and time one recompilation
  and relink. Both measurements include build-tool startup and, for shared
  OpenCV, CMake's copy-if-different check on staged libraries. The source
  checkout stays unchanged.
- Use CMake's compiler launcher with `/usr/bin/time`. Count exactly two
  compiler invocations for a full build and one for an incremental build.
  Report the maximum compiler RSS per build, excluding the linker. RSS
  refers to the largest observed process, not summed concurrent memory.
- Run the rebuilt application in a fresh process. Runtime RSS covers
  startup, frame generation, processing and writing all output bytes.
  Each run must match its own prebuilt output byte for byte. After all
  rounds, rebuild missing targets and match every packaged file digest.

`deployment.csv` records payload sizes and output checks. `samples.csv`
preserves collection order. `medians.csv` reports wall milliseconds
and peak bytes. macOS reports bytes and GNU time reports KiB, converted
to bytes here. `manifest.json` includes toolchain, comparison inputs,
OpenCV target hashes, package files and system dependencies. Use
`python3 -B benchmark/deployment/test_measure.py` for the checker tests.

## Compilation experiments

Run these consumers from the repository root with the system C++17
compiler on macOS or Linux. Choose new result paths for each collection.

```sh
python3 -B benchmark/deployment/headers.py --out build-compile-cost-release/headers --trace
```

Omit `--trace` for GCC. The runner compiles each public smoke-test
header and the model input recipe in isolation. It writes a single
include directive, then measures an object compile with Release flags.
Three shuffled passes give minimum, median and maximum wall times.
They include compiler startup and exclude link time. No operator is called.

With Clang the runner also compiles the real P12.2 `preprocess.cpp`
three times with `-ftime-trace`. Open the local JSON files in a trace
viewer for event details. The CSV keeps Clang's inclusive counters in
milliseconds. Class and function parsing can overlap instantiation.
Optimizer and code generation passes are inside the back end. Do not
add nested counters or compare trace time directly to a build time.
