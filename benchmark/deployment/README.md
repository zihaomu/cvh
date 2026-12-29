# Cost of a C++17 consumer

See the [Apple M5 and EPYC results](results/2026-12-27/README.md).
The [compilation study](results/2026-12-28-compile/README.md) covers
header selection, Clang traces, PCH and initial integration from source.
The [GCC inlining study](results/2026-12-28-gcc-inlining/README.md)
compares consumer compile costs and runtime for the draft patch.
The [PR review](results/2026-12-29-pr35/README.md) checks the remaining
Resize and Core findings.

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

The [arithmetic and color study](results/2026-12-28-hotspots/README.md)
compares a bare include, direct arithmetic, matrix expressions and constant
versus runtime color conversions on two revisions with identical flags.
The [EPYC follow-up](results/2026-12-28-hotspots-layout/README.md) tests
four link positions and each header change separately.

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

### Build size and precompiled headers

```sh
python3 -B benchmark/deployment/scale.py --static ../opencv/build-slim \
  --build build-compile-cost-release/scale-build --out build-compile-cost-release/scale
```

Supply a prebuilt static Core and Imgproc. Use a dedicated directory.
The runner reuses its CMake configurations and cleans only those consumer
targets between rounds. It builds each configuration serially three times,
including the link. There is one translation unit combining the existing
main and transform, plus 0, 9 or 49 files that each check the input frame.
All checks run before preprocessing. Only one file calls resize and
color conversion. This models a shared header reaching many light users.

- `plain` includes the operation headers in all files.
- `pch` precompiles the same headers privately on the application target.
  The initial compile includes PCH creation. Subsequent edits keep it.
- `narrow` includes just the matrix header in the helper files, with PCH off.

The runner counts compiler invocations and inspects object, executable and
PCH timestamps. A no-op build must leave those files untouched. The active
and leaf measurements touch one private source file, recompile exactly one
object and relink. The timestamp wait is excluded. Check the entire output
after every link against that backend's first run, then apply the normal
cross-backend tensor check. Peak bytes refer to one compiler process.
Use Unix Makefiles and CMake 3.16+ with GCC or Clang.
The runner checks the cached compiler, Release flags and optimization
mode in each configuration and verifies the inputs again after timing.

### First use from source

Use a native compiler without custom CXXFLAGS, LDFLAGS, toolchain files
or launchers. Use trusted, single-root source archives and the same
consumer files as the benchmark in your checkout. The following commands
pin the inputs of the December 28 comparison.

```sh
dir=build-compile-cost-release
mkdir -p "$dir"
curl -fL https://codeload.github.com/zihaomu/cvh/tar.gz/a67171d7d462486376c452c146339c863d014918 -o "$dir/cvh.tar.gz"
curl -fL https://codeload.github.com/opencv/opencv/tar.gz/d48bf69f65444a13f8a34b8982b083c1b78fa0e8 -o "$dir/opencv.tar.gz"
python3 -B benchmark/deployment/first_use.py --cvh "$dir/cvh.tar.gz" \
  --opencv "$dir/opencv.tar.gz" --out "$dir/first" --jobs 2
```

Time three fresh extractions through first successful run with two build
jobs and the original two-file application. Each result includes extraction,
SDK configuration and compilation if needed, application configuration,
compilation, link and execution. The application uses the OpenCV build tree
directly. Execution includes process startup, input creation and output.
Use the operator suite for kernel latency. Only static Core, Imgproc and
their dependencies are built. The
JSON records the archive identities, option list and toolchain. Allow warm
filesystem caches. Network transfer and toolchain installation are separate.
Compare with the prebuilt results above when the SDK is already available.

### Isolating the color conversion call

The [Apple](results/2026-12-28-compile/apple-m5/color.csv) and
[EPYC](results/2026-12-28-compile/epyc-9334/color.csv) controls use
the original `preprocess.cpp` from this directory. Work on a private copy
in a build directory. Use the same header search paths as `headers.py`
with `-DUSE_CVH` and this directory on the include path.

1. Compile the original as `generic`.
2. For `pack`, keep all includes, remove the temporary `rgb` matrix
   and the `cvtColor` call. In the existing planar output loop replace
   `rgb.data[3 * i + c]` with `resized.data[3 * i + (2 - c)]`.
3. For `pack_narrow`, also drop the unused `cvh/imgproc/cvtcolor.h` include.

Use `c++ -std=c++17 -O3 -DNDEBUG`. Compile `main.cpp` once. Time only
the single operation file with `-c`, rotating the starting variant in
each of three rounds. Link each object with the same main object and
compare all 602,112 output bytes. The fixed example produces a new
continuous U8 BGR image. For strided data use row pointers and step.

The single-file medians were 3.865, 1.273 and 1.158 s on M5 and 3.510,
2.669 and 2.166 s on EPYC. Link time and execution are excluded. This
specialized packing loop changes the work submitted to the compiler.
It is a diagnostic control. The deployment comparison continues to use
the same resize and color conversion APIs on both backends.
