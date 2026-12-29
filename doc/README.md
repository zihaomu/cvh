# cvh documentation

## Use cvh

| I want to… | Start here |
| --- | --- |
| Track adoption and integration work | [Deployment, build costs, quick start and detection](p12-adoption.md) |
| Build an application | [Include the headers or use CMake](../README.md#usage) · [Examples](../examples/) |
| Check operator support | [Core and Imgproc API coverage](opencv-core-imgproc-api-coverage.md) · [Core limits](../include/cvh/core/readme.md) · [Imgproc limits](../include/cvh/imgproc/readme.md) |
| Work with image buffers | [Mat ownership, strides and ROI](mat-contract-v1.md) · [Image codecs](../include/cvh/imgcodecs/readme.md) · [Window display](../include/cvh/highgui/readme.md) |
| Prepare model inputs | [Pipeline API and supported formats](pipeline-module-design.md) · [Run an ONNX classifier on an image or NV12/NV21 frame](p9-model-input.md) |
| Detect objects in a photo | [YOLOX-Nano with ONNX Runtime](yolox.md) |
| Learn how an operator is optimized | [Resize and Canny tutorials in English and Chinese](tutorial/README.md) |

## Read or reproduce measurements

| Question | Evidence |
| --- | --- |
| How large is a consumer? | [Measured deployment, build and memory costs](../benchmark/deployment/results/2026-12-27/README.md) · [Deployment benchmark](../benchmark/deployment/README.md) |
| How long will my build take? | [First use, PCH and 1/10/50-file builds](../benchmark/deployment/results/2026-12-28-compile/README.md) · [Arithmetic and color dispatch](../benchmark/deployment/results/2026-12-28-hotspots/README.md) · [Include guidance](../README.md#keeping-builds-fast) |
| Did faster compilation affect runtime? | [EPYC diagnosis](../benchmark/deployment/results/2026-12-28-hotspots-layout/README.md) · [GCC inlining](../benchmark/deployment/results/2026-12-28-gcc-inlining/README.md) · [Resize](../benchmark/deployment/results/2026-12-29-pr35/README.md) · [Core](../benchmark/deployment/results/2026-12-29-pr35/core.md) · [Repairs](../benchmark/deployment/results/2026-12-29-pr35/repairs.md) · [ROI ratios](../benchmark/deployment/results/2026-12-29-pr35/roi.md) · [Decision](../benchmark/deployment/results/2026-12-29-pr35/decision.md) |
| How does cvh compare with OpenCV? | [Full-suite summary](../README.md#performance-vs-opencv) · [Reports and raw data](../benchmark/opencv_compare/results/README.md#current-snapshot) · [Reproduction steps](../benchmark/opencv_compare/README.md#reproduce-a-full-snapshot) |
| What changed in the five P10 batches? | [Paired cvh timings on Apple M5 and AMD EPYC](p10-performance.md) |
| Which performance gates remain open? | [Post-merge rerun](p11-release.md#post-merge-checks) · [Six pairs per host](../benchmark/opencv_compare/results/2026-12-27-p11-postmerge/README.md) · [Regression review](p11-release.md#p113-follow-up) · [Controls and M5 repeatability](../benchmark/opencv_compare/results/2026-12-25-p11-gates/README.md) · [Candidate decisions](../benchmark/opencv_compare/results/2026-12-25-p11-gates/README.md#isolated-product-experiments) |
| Which regressions survived layout changes? | [GCC and EPYC measurements](../benchmark/opencv_compare/results/2026-12-25-p11-layout/README.md) · [F32 and pyramid decisions](../benchmark/opencv_compare/results/2026-12-25-p11-layout/README.md#odd-size-copy-and-decision) |
| How did the F32 swap candidate perform? | [Integration review and reverse controls](../benchmark/opencv_compare/results/2026-12-27-p11-f32-review/README.md) · [AVX2 and Universal Intrinsics results](../benchmark/opencv_compare/results/2026-12-26-p11-f32-swap/README.md) · [Isolated checks and code placement](../benchmark/opencv_compare/results/2026-12-26-p11-f32-swap-isolation/README.md) |
| Can load, layout or buffer reuse explain the misses? | [EPYC attribution and M5 Bayer and Accumulate controls](../benchmark/opencv_compare/results/2026-12-26-p11-attribution/README.md) · [M5 paired medians](../benchmark/opencv_compare/results/2026-12-26-p11-attribution/m5-original-summary.md) · [Per-call CPU timing](../benchmark/opencv_compare/results/2026-12-26-p11-call-checks/m5.md) |
| What blocks the Accumulate PR? | [EPYC forward, reverse and CPU controls](../benchmark/opencv_compare/results/2026-12-27-p11-accumulate-controls/README.md) · [Draft #29](https://github.com/zihaomu/cvh/pull/29) |
| Why did M5 Accumulate vary? | [Input checks and operation dispatch](../benchmark/opencv_compare/results/2026-12-26-p11-accumulate/README.md) · [C++ trials on M5 and EPYC](../benchmark/opencv_compare/results/2026-12-26-p11-accumulate-dispatch/README.md) |
| Why did sparse connected components slow down? | [EPYC kernel placement and matched-address trials](../benchmark/opencv_compare/results/2026-12-26-p11-call-checks/epyc.md) |
| When can a placement effect go to merge review? | [Decision and sign-off](../benchmark/readme.md#性能优化的合入裁决) · [F32 swap and Accumulate on two hosts](../benchmark/opencv_compare/results/2026-12-27-p11-merge-review/README.md) |
| How do I test a regression? | [Paired regression checks](../benchmark/readme.md#配对验收) · [Timing attribution](../benchmark/readme.md#超限原因复核) · [Confirmed placement effects](../benchmark/readme.md#确认布局干扰后的验收) · [GCC layout controls](../benchmark/readme.md#gcc-链接布局对照) · [Operator comparison runner](../benchmark/opencv_compare/README.md) |
| What does Pipeline fusion achieve? | [P11 results](p11-release.md#post-merge-checks) · [Internal measurements](../benchmark/results/internal/pipeline/README.md) · [Timing criteria](pipeline-performance-proof-plan.md) |

## Develop and validate cvh

Read the [0.1.0 release notes](release-notes-0.1.0.md) and
[changelog](../CHANGELOG.md). The [P11 release checklist](p11-release.md)
tracks validation and publication status.

- [Contribute a change](../CONTRIBUTING.md) or [report a vulnerability privately](../SECURITY.md).

- [Design and public targets](design.md) describes the header-only product boundary.
- [CPU dispatch](cpu-optimization.md) explains runtime selection and fallback.
  [GEMM](gemm-optimization.md) covers numeric behavior, packing and threading.
- [Kernel review checklist](opencv-ui-kernel-migration-checklist.md) covers
  implementation, correctness and performance requirements.
- The [test guide](../test/readme.md) and [CI and release checks](ci.md) describe
  local validation, platform jobs and outstanding release evidence.

## Maintain these docs

Keep API limits with the module, test counts in the
[gate expectations](../test/ci/header_gate_expectations.json) and measurements
with their CSV and metadata. Publish corrections as new dated reports in
English. Keep previous reports intact.

Keep unresolved work in the relevant guide. Completed rollout logs live in
[Git history](https://github.com/zihaomu/cvh/tree/26df35cc98f0d3fb83cbe954743381f668e15a62/doc).
Use portable paths, update this index with document changes and run
`./scripts/check_docs.sh` and `git diff --check` from the repository root.
