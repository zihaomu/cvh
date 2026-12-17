# cvh 0.1 Release Readiness And Next-Stage Plan

Updated 2026-12-17

Historical baseline: `cbd5076` (`release: align support scope and auto dispatch reporting`)

Current stage: P7.2 and P7.3 verified, P7.4 evidence collected under the
[P8 execution plan](cvh-v0.1-p8-correctness-and-release-plan.md).
The owner authorized branch CI only. Publication is on hold. Unresolved
performance regressions also preclude release approval.

## 1. Purpose

`cvh` now has a stable pure header-only product boundary and a useful subset of
Core, Imgproc, Imgcodecs, and optional HighGUI. The remaining work before
`0.1.0` is productization rather than another broad implementation expansion.

This plan owns only unfinished release and post-release work. Completed cleanup
details remain available through Git history and are not repeated here.

## 2. Current Product Baseline

### Public targets

```cmake
cvh::headers
cvh::highgui
```

- `cvh::headers` provides Core, Imgproc, and Imgcodecs.
- `cvh::highgui` depends on `cvh::headers` and propagates only the platform GUI
  libraries needed by inline HighGUI code.
- Neither target produces a cvh binary library.
- Tests and benchmarks are disabled in the default product configure.

### CPU optimization

- `CVH_ENABLE_OPTIMIZATION` is the only public CPU optimization policy.
- The default value is `ON`.
- OpenCV Universal Intrinsics, NEON, and AVX2 compile/runtime availability are
  internal implementation facts.
- Scalar fallback remains available when optimization is disabled or no
  accepted optimized path applies.

### Current validation

- public-header self-containment checks;
- multi-translation-unit ODR checks;
- install-tree CMake consumer checks;
- Core, Imgproc, Imgcodecs, HighGUI, and ISA correctness tests;
- Linux x86 correctness and sanitizer workflow;
- optional product-auto OpenCV comparison workflow with forced UI/scalar diagnostics.

## 3. Completed Release-Readiness Work

### P7.0: Product identity and fact ownership

- Project branding, namespace, CMake package, and public targets use `cvh`.
- README and design documents describe an independent OpenCV-style project,
  not an OpenCV distribution.
- API support, tests, and dated benchmark artifacts have defined owners.

Status: complete, with documentation consistency now enforced by the dedicated
cleanup plan.

### P7.1: Pure header-only product boundary

- Product implementation source files and compiled project backends are gone.
- HighGUI is an optional inline header module with platform system-library
  dependencies.
- Core and Imgproc optimized paths are inline header implementations.
- The public CPU configuration is reduced to one policy switch.
- Default CMake configuration creates interface targets only.
- The required hosted gate and optional OpenCV comparison have separate roles.

Status: complete in `d96bfde`.

## 4. P7.2: User Onboarding And Release Packaging

Candidates `8a77ed7`, `4d65a69`, `0216f4a`, `554e825`, `3b13076`,
`bb1364a`, `8bcf50b`, `a3b06a7`, `4e86ab1`, `57a4df8`, `898c8e0`, `742cfe4`,
`7040e28` and `6117e29` passed the local
[archive preflight](release-checklist.md)
and three external example tests in each integration mode. See the
[P8 execution record](cvh-v0.1-p8-correctness-and-release-plan.md) for CI status.

### 4.1 Supported integration paths

README must provide tested examples for:

1. direct include;
2. installed CMake package;
3. `FetchContent` pinned to a release tag or commit.

Each path must explain:

- the C++17 requirement;
- when to link `cvh::headers` versus `cvh::highgui`;
- how to request a scalar-only build;
- that HighGUI may require platform GUI development libraries.

### 4.2 Product examples

Provide small public-API examples for:

- Mat and Core operations;
- image read, resize/color conversion, and write;
- an in-memory preprocessing pipeline;
- optional HighGUI display.

Examples must not include internal headers, depend on repository source paths,
or require OpenCV libraries.

### 4.3 Release files

Add and validate:

- `CHANGELOG.md`;
- `CONTRIBUTING.md`;
- `SECURITY.md`;
- a release checklist;
- source archive and checksum generation.

### 4.4 Acceptance criteria

- [x] A clean external directory can use all three supported integration paths.
- [x] Product examples compile in CI.
- [x] The source archive installs and is consumed without the repository build tree.
- [x] Release documentation contains no developer-machine paths.

## 5. P7.3: Cross-Platform Quality Gates

[Candidate CI](https://github.com/zihaomu/cvh/actions/runs/50036692371)
passed all six jobs on the measured revision `6117e29`.
Linux GCC, Clang and Windows each ran 25 CTest targets, macOS ran 24.
Installed examples passed on all three systems. The native AVX2 and NEON
jobs exercised the forced GEMM dispatches. Default MSVC reported fallback,
and its separate AVX2 build passed all five applicable tests. The Linux
sanitizer run skipped the optional HDR fixture and two NEON-only GEMM cases.

### Required platform matrix

| Platform | Toolchain | Required coverage |
| --- | --- | --- |
| Linux x86-64 | GCC and Clang | headers, unit tests, x86 ISA, sanitizers, install consumer |
| macOS ARM64 | AppleClang | headers, NEON runtime paths, HighGUI compile, install consumer |
| Windows x64 | MSVC | headers, AVX2 compile/runtime where available, HighGUI compile, install consumer |

Additional configurations:

- C++17 required build;
- C++20 compatibility build;
- optimization-disabled scalar compile/runtime smoke;
- optional OpenCV contract and comparison builds.

Acceptance criteria:

- [x] Required workflows run continuously rather than only on developer machines.
- [x] Installed consumers pass on all three platforms.
- [x] Architecture-specific tests report compile-only versus runtime execution explicitly.
- [x] Test inventory and skip expectations remain machine-readable.

## 6. P7.4: Current Performance Baseline

The [current comparison](../benchmark/opencv_compare/results/2026-12-17-p8-followup/README.md)
uses `6117e29` on both hosts. The internal gate failed on both. The following
measurements document the earlier fixes.

[Initial measurements](../benchmark/opencv_compare/results/2026-12-14-p8/README.md)
exposed an x86 cancellation error in the 512-square GEMM comparison.
The [replacement measurement](https://github.com/zihaomu/cvh/actions/runs/49241549591)
passed the original numerical tolerance. The [candidate evidence](../benchmark/opencv_compare/results/2026-12-14-p8-candidate/README.md)
records every session. On Apple M5, three Core and zero Imgproc rows exceeded
8% in every pair. Linux had 32 Core and five Imgproc rows above the limit in
all three pairs.

The [follow-up on 554e825](../benchmark/opencv_compare/results/2026-12-14-p8-recovery/README.md)
repeated the original protocol. In the primary series, all 40 U8 Normalize
and six F32 nearest-neighbor cases stayed within 8% on both platforms.
No reshape case exceeded 8% in all three pairs. Linux had two recurring
Core regressions and one Imgproc regression. Apple M5 had six Core and
one Imgproc. Every failed session remains visible. The measurements do
not support a blanket Pipeline or OpenCV speed advantage.

The [ARM64 and x86 retest](../benchmark/opencv_compare/results/2026-12-14-p8-dispatch/README.md)
covers 8bcf50b after restricting two optimizations to ARM64. Nine original
targets met the 8% limit in every primary pair. The Apple gradient missed
it once. All 16 additional Linux Norm and transform cases stayed within
the limit on a Xeon Platinum 8573C. The earlier run used an EPYC 7763.
The two CPU models require separate performance conclusions.

Required reports:

- Apple ARM64;
- Linux x86-64;
- internal baseline/current regression;
- product-auto cvh versus upstream OpenCV comparison, plus forced UI/scalar diagnostics.

Every report records:

- cvh and OpenCV revisions;
- compiler, build type, OS, architecture, and CPU;
- thread count and runtime flags;
- requested and actual dispatch path;
- sampling parameters and raw CSV location.

Acceptance criteria:

- [x] README points to an English report generated from the release candidate.
- [x] Product-auto reports record specialized ISA paths; forced UI diagnostics exclude them.
- [x] Regressions are separated from accepted numerical or implementation changes.
- [x] Dated reports remain immutable after publication.

## 7. `cvh 0.1.0` Definition Of Done

### Product and documentation

- [x] README, design, API coverage, CI, and optimization documents agree.
- [x] Supported API claims are traceable to tests.
- [x] Public target and configuration examples are executable.

### Integration and release

- [x] Direct include, install package, and FetchContent consumers pass.
- [ ] Version, tag, package version, changelog, and release notes agree.
- [ ] Source archive and checksum are published and independently verified.

### Correctness and platforms

- [x] Linux GCC/Clang required gate passes.
- [x] macOS ARM64 required gate passes.
- [x] Windows MSVC required gate passes.
- [x] Sanitizers and install-tree consumers pass.

### Performance

- [ ] The current English performance report matches the release commit.
- [x] Scalar, UI, NEON, and AVX2 forced-path tests cover accepted GEMM dispatch.
- [ ] Important Core and Imgproc anchors have no unexplained regression.

### Performance follow-up

The [ten-case investigation](../benchmark/opencv_compare/results/2026-12-14-p8-residual/README.md)
and [retest](../benchmark/opencv_compare/results/2026-12-14-p8-dispatch/README.md)
retain the original per-pair gate. The [lighter-load control](../benchmark/opencv_compare/results/2026-12-15-p8-variance/README.md)
reused the same five M5 executables. None of the 37 cases that failed
five of six pairs reached that count again. Pipeline rows exceeding 3%
CV fell from 138 to 39 out of 144. This shows substantial timing variation.
The experiment cannot establish a single cause.

The [Core candidate](../benchmark/opencv_compare/results/2026-12-15-p8-core/README.md)
exposed two F32 scalar MIN regressions on M5. The [follow-up](../benchmark/opencv_compare/results/2026-12-15-p8-f32/README.md)
resolved both. The three Linux hosts all met the original threshold for
640×480 C3 channel insertion and 32×32 matrix minimum in every pair.
The 1920×1080 C3 release and create case failed five of nine pairs.

The [row and contour candidate](../benchmark/opencv_compare/results/2026-12-15-p8-rows/README.md)
exposed a Linux C3 sum-of-squares regression. The [blocked kernel](../benchmark/opencv_compare/results/2026-12-15-p8-squares/README.md)
cleared it but slowed 1080p C1 on Apple M5. The [ARM64 follow-up](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/README.md)
passed both 1080p C1 thread settings in all six M5 pairs. The Linux
Xeon 8370C passed all nine 1080p C3 creation pairs. M5 still missed
four of six alternating-shape pairs against the original baseline.

In that run, the Xeon repeated both 1080p reshape
misses. M5 repeated the all-zero 1080p findNonZero miss six times
and the 32×32 convertScaleAbs miss five times. M5 Pipeline rows above
3% CV changed from 121 to 48 of 144 with the same binary. Report
individual device and cache results only.

The [latest follow-up](cvh-p8-g6.md) found 27 recurrent misses on M5 and
nine on the EPYC 9V45. The Linux F32 zero and sparse-tail scans missed
all six pairs at both resolutions. M5 still has a group of 640×480 misses
and a recurring 1080p alternating-shape creation miss. Both platforms
failed the internal gate and both Pipeline family comparisons.

The [P8 execution plan](cvh-v0.1-p8-correctness-and-release-plan.md)
tracks the implementation, CI, archive verification and open risks.

### Preflight decision

Keep the candidate unpublished. `VERSION.txt`, the generated package,
`find_package(cvh 0.1.0 EXACT)` and the unreleased change log agree.
The [acceptance record](cvh-p8-g6.md) includes the local archive digest.
The [Linux collection](https://github.com/zihaomu/cvh/actions/runs/50036686664),
M5 measurements and primary CI used `6117e29`. The [report correction](cvh-p8-g6h.md)
preserved every aggregate CSV row and gate decision. No tag or public release
was created. Resolve the open performance issues and verify a release revision
before requesting publication.

## 8. Post-Release Priorities

After `0.1.0`, expand only APIs justified by real pipelines and shared
infrastructure.

Priority order:

1. batch data movement and channel operations;
2. quantization-friendly Core operations;
3. connected components, contour, and shape analysis;
4. feature extraction needed by practical applications;
5. additional geometry and preprocessing fusion only when benchmarks show a
   material benefit.

New optimized paths must include forced-path correctness tests, internal
regression measurements, and a documented fallback.

## 9. Delivery Order

```text
documentation current-state cleanup
    -> P7.2 onboarding and release files
    -> P7.3 cross-platform CI
    -> P7.4 release-candidate performance baseline
    -> cvh 0.1.0
    -> selective API and performance expansion
```

The release is blocked by product adoption, platform verification, and current
performance evidence—not by reaching complete OpenCV API coverage.
