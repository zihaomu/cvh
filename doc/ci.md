# Continuous Integration

Updated 2026-12-14

## 1. Scope

CI has three separate responsibilities:

| Workflow | Role | Required for normal changes |
| --- | --- | --- |
| `CI` | Complete optimized header-only correctness gate | Yes |
| `x86 correctness` | x86-64-v3, AVX2/FMA, and sanitizer coverage | Scheduled/manual |
| `CI Compare On Demand` | Product-auto cvh versus upstream OpenCV performance visibility | No |

The required correctness gate and the optional OpenCV comparison are not the
same policy. Both use the complete accepted optimization configuration; the
comparison additionally records per-case algorithm, dispatch and observed ISA.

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
triggers. GitHub had disabled the scheduled workflow for inactivity at the
P8 review, so P8 uses the main workflow as evidence.
It invokes `scripts/ci_x86_correctness.sh` and contains two builds:

- x86-64-v3 Release correctness;
- sanitizer-focused correctness.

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

The cvh executable uses product `Auto` dispatch. Eligible specialized NEON or
AVX2 kernels take priority over OpenCV UI and scalar fallbacks; the report names
the implementation `cvh_auto` and records the actual dispatch and ISA. Forced
`ui` and `scalar` remain available for diagnostic runs.

Run a local quick comparison with:

```bash
CVH_COMPARE_PROFILE=quick \
CVH_COMPARE_IMPLS=auto \
CVH_COMPARE_THREADS=1 \
./scripts/ci_compare_log_only.sh
```

The workflow uploads Markdown, CSV, metadata, and environment artifacts. It
fails for build, execution, or malformed-report errors; raw performance
variance is not currently a required correctness gate.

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

For candidate evidence dispatch CI Compare On Demand with
`release_candidate=true`. The dedicated runner records both internal suites,
all three comparison modes and three independent Pipeline sessions. Inspect
the internal gate summaries and stability classification even on a successful
measurement job.

For an internal-only check, dispatch the same workflow with
`internal_only=true` and leave `release_candidate` off. Two independent
Linux runners each execute the same three baseline/candidate pairs without
building OpenCV. Check each artifact's CPU model and compare timings only
within a runner. The scheduler may allocate the same CPU model twice.
For a direct comparison with an earlier revision, set `internal_baseline`
to its full 40-character ancestor SHA. Leaving it empty uses the P8
baseline `5aded64`. This input has no effect on the full candidate run.
The full candidate mode takes precedence if both options are selected.
These manual modes measure the selected branch and ignore `pr_number`.
Each mode has its own concurrency group per commit. Starting a retest of a
new revision preserves the run for the previous one. A repeated request
for the same mode, commit and internal baseline supersedes the earlier request.

## 7. Maintenance Rules

- Keep tests and benchmarks opt-in in the default product configure.
- Do not introduce alternative public build modes for scalar, UI, or ISA paths.
- Forced dispatch belongs to tests and benchmarks, not consumer CMake targets.
- Preserve machine-readable reports on failure.
- Update workflow, script, expectations, and this document in the same change.
- Keep product-auto as the default comparison; use forced UI/scalar only for
  dispatch and fallback diagnostics.
