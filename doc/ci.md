# Continuous Integration

## 1. Workflow map

| Workflow | What it runs | When |
| --- | --- | --- |
| [CI](../.github/workflows/ci.yml) | Header-only contracts, platform tests, x86 runtime and sanitizers, upstream differential tests | Pull requests, pushes to `main` and manual runs |
| [x86 correctness](../.github/workflows/ci-x86-correctness.yml) | Standalone x86-64-v3 and sanitizer checks | Scheduled or manual |
| [ONNX ARM64](../.github/workflows/onnx-arm64.yml) | SqueezeNet classifier and NV12/NV21 replay on hosted Linux ARM64 | Changes matching the workflow paths or manual runs |
| [CI Compare On Demand](../.github/workflows/ci-compare-on-demand.yml) | cvh Auto versus OpenCV performance reports | On demand |

Hosted ARM64 checks validate [example compatibility](p9-model-input.md).
Measuring latency and peak memory on a named edge device remains open.

## 2. Required Header-Only Gate

`.github/workflows/ci.yml` runs on pushes to `main`, pull requests, and manual
dispatch. Its stable check is:

```text
CI / Header-only UI
```

The stable name is retained for branch-protection compatibility. The actual
configuration is the single public optimized product target:

```text
CMAKE_BUILD_TYPE=Release
CVH_BUILD_TESTS=ON
CVH_BUILD_BENCHMARKS=OFF
CVH_ENABLE_OPTIMIZATION=ON
```

`scripts/ci_headers_all.sh` performs:

1. environment fingerprint logging;
2. documentation link, index, vocabulary, local-path, and current-report checks;
3. public-header and install-tree consumer contracts;
4. fixture manifest validation;
5. a clean Release configure and complete build;
6. full CTest execution;
7. explicit Core and Imgproc GoogleTest XML generation;
8. architecture-aware test-count and zero-skip validation.

Both architectures must execute exactly 234 Core tests and 238 Imgproc
tests with zero failures and zero skips. The [test inventory](../test/ci/header_gate_expectations.json)
includes the in-place F32 color swap, forced dispatch and tail cases, and
all four Accumulate operations on strided ROIs with and without a mask. Verify both architecture entries against the
GoogleTest XML reports when adding a test.

The build covers `cvh::headers`, `cvh::highgui`, scalar fallback, OpenCV UI,
and compiled specialized ISA paths applicable to the runner. It does not build
a project binary library.

Run it locally with:

```bash
CVH_CI_PARALLEL=2 ./scripts/ci_headers_all.sh
```

Reports are written under:

```text
build-ci-headers-ui/test-reports/
```

The workflow uploads them even when tests fail.

## 3. x86 Correctness Gate

The main `CI` workflow runs this gate on each change it checks. The separate
`.github/workflows/ci-x86-correctness.yml` also defines weekly and manual
triggers. Both invoke [the x86 script](../scripts/ci_x86_correctness.sh) for two builds.

- x86-64-v3 Release correctness
- sanitizer-focused correctness

This gate owns real x86 AVX2/FMA runtime evidence. A successful compile on a
non-x86 machine is not reported as runtime coverage.

Run it on an x86-64 host with:

```bash
CVH_X86_CI_PARALLEL=2 \
CVH_X86_SANITIZER_PARALLEL=2 \
./scripts/ci_x86_correctness.sh
```

## 4. Product-Auto OpenCV Comparison

`.github/workflows/ci-compare-on-demand.yml` is an optional performance
workflow. It can be triggered by:

- manual dispatch;
- the compare repository-dispatch event;
- a labeled pull request after synchronization or reopening.

The `ci/run-opencv-compare` label is managed by
`.github/workflows/ci-compare-toggle.yml` through the authorized
`/cvh-compare on` and `/cvh-compare off` commands.

The comparison configuration is fixed to:

```text
CVH_COMPARE_IMPLS=auto
CVH_COMPARE_THREADS=1
```

The cvh executable uses product `Auto` dispatch. The report names the
implementation `cvh_auto` and records the actual dispatch and observed ISA. Forced
`ui` and `scalar` remain available for diagnostic runs.

Run a local quick comparison with:

```bash
CVH_COMPARE_PROFILE=quick \
CVH_COMPARE_IMPLS=auto \
CVH_COMPARE_THREADS=1 \
./scripts/ci_compare_log_only.sh
```

The quick comparison uploads Markdown, CSV, metadata and environment artifacts.
For a [full snapshot](../benchmark/opencv_compare/README.md#full-linux-snapshot),
supply the full cvh commit SHA as `full_revision` on manual dispatch. This mode
collects three CSV and metadata pairs on a single runner with the pinned
OpenCV build. Timing variance does not block the correctness gate.

## 5. Branch Protection

Only the stable required correctness check should block normal merges. The
OpenCV comparison and scheduled x86 workflow are additional evidence and must
not leave pull requests waiting for an event that does not run on every commit.

## 6. Platform coverage

The main workflow runs GCC on Ubuntu, Clang with C++20 on Ubuntu,
AppleClang on macOS 15 ARM64, and MSVC on Windows x64. The latter three
build an installed CMake consumer and the optional GUI preview, then run
the headless examples. GCC checks installation, direct inclusion and a
commit-pinned FetchContent checkout. CTest XML is retained per platform.
CMake reports when the x86 smoke target is compile-only. Inspect the runtime
dispatch assertions before attributing execution to an ISA. Platform jobs
store a verbose GEMM report with per-test skips. When the Windows AVX2 probe
succeeds, a separate MSVC build runs the same GEMM suite with `/arch:AVX2`.
The x86 Linux sanitizer build also runs the ISA suite.

The same workflow runs the existing x86-64-v3 sanitizer script and builds
the pinned upstream core and imgproc for separate optimized and scalar
differential runs. Only the comparison targets link those libraries.

The header job also runs `python3 -B benchmark/common/test_benchmark_report.py`.
It replays the [P11 internal comparisons](../benchmark/opencv_compare/results/2026-12-25-p11-regressions/README.md)
and checks the distinction between a measured slowdown and invalid data.
A green replay confirms the expected verdicts, including historical failures.
The same job runs `python3 -B benchmark/common/test_gcc_layout.py` to
verify address coverage, measurement order and the per-pair limit.
It also tests the [merge review](../benchmark/readme.md#性能优化的合入裁决)
against archived runs and a controlled test fixture. A successful test
of the manual review path still requires the measured report to exit 1.
CI neither signs off an exception nor clears a performance gate.
Dedicated hosts measure [new timings](../benchmark/readme.md#配对验收)
and [layout sensitivity](../benchmark/readme.md#gcc-链接布局对照).

## 7. Release checks

The [P8 release review](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-v0.1-p8-correctness-and-release-plan.md)
left the [G47 performance gates](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-p8-g47.md)
open. The [P10 results](p10-performance.md) cover selected cases only.
Before publishing 0.1.0, verify the following on the release candidate.

- Match the version, package, tag, changelog and release notes. Check the
  support table against tests and examples, using portable paths. Include
  contribution guidelines and a private reporting channel in the release docs.
- Run the platform, header, ODR, sanitizer and upstream checks. Exercise
  direct inclusion, FetchContent and installed consumers outside the checkout.
- Check forced scalar, UI, NEON and AVX2 paths where available. Review
  unexplained regressions, the [Core stability check](cpu-optimization.md#stability-check)
  and [Pipeline measurements](pipeline-performance-proof-plan.md).
- Link an English Auto report for the release revision from the README.
  Retain CSV, metadata, observed routes and regression decisions.
- Verify the source archive installs independently of the build tree.
  Publish the archive and checksum together and independently verify them.

### Verify a local source archive

Create the archive from the exact commit under review. Run these commands in
Bash from a clean checkout with Git, gzip and shasum available. Keep the
artifacts outside the checkout. Use a fresh destination for each revision.

```bash
set -euo pipefail
rev=$(git rev-parse HEAD)
version=$(cat VERSION.txt)
name="cvh-$version-${rev:0:12}"
work=$(mktemp -d)
git archive --format=tar --prefix="$name/" "$rev" | gzip -n > "$work/$name.tar.gz"
cd "$work"
shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256"
shasum -a 256 -c "$name.tar.gz.sha256"
test "$(gzip -cd "$name.tar.gz" | git get-tar-commit-id)" = "$rev"
tar -xzf "$name.tar.gz"
test "$(cat "$name/VERSION.txt")" = "$version"
cmake -S "$name" -B package -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/prefix"
cmake --install package
cp -R "$name/examples" consumer
cmake -S consumer -B installed -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$work/prefix"
cmake -S consumer -B direct -DCMAKE_BUILD_TYPE=Release -DCVH_SOURCE="$work/$name" -DCVH_ENABLE_OPTIMIZATION=OFF
for mode in installed direct; do
  cmake --build "$mode" --parallel 2
  (cd "$mode" && ctest --no-tests=error --output-on-failure)
done
```

After the commit is available upstream, use the same external consumer with
`-DCVH_REVISION="$rev"` in a separate build directory for FetchContent.
The [CI workflow](../.github/workflows/ci.yml) uses the runner's Git checkout
as a local mirror for this check. Confirm the fetched commit and inspect the
include paths and dynamically linked libraries. Before publication, verify
the archive digest independently on a second host and repeat the consumer
checks there. A local archive alone does not establish a published release.

## 8. Maintenance Rules

- Keep tests and benchmarks opt-in in the default product configure.
- Do not introduce alternative public build modes for scalar, UI, or ISA paths.
- Forced dispatch belongs to tests and benchmarks, not consumer CMake targets.
- Preserve machine-readable reports on failure.
- Update workflow, script, expectations, and this document in the same change.
- Keep product-auto as the default comparison; use forced UI/scalar only for
  dispatch and fallback diagnostics.
