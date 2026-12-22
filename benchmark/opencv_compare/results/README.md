# OpenCV Comparison Results

## Internal timing controls

[2026-12-17 P8 reporter validation](2026-12-17-p8-gate/README.md) records
same-binary comparisons on M5, separate builds on two Linux runners and
a short-call diagnostic.

## Current Snapshot

[2026-12-22 P8 image operators and normal sampling](2026-12-22-p8-simd/README.md)
compares 1a48656 with c0e16e0 on Apple M5 and AMD EPYC 9V45. It includes
NEON transposition and perspective interpolation, x86 normal sampling and
Sobel, a repeat of 512-square GEMM, and Pipeline working set measurements.
Both release timing gates remain open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-22-p8-simd-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-22-p8-simd-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-22-p8-simd-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 9V45 | [English report](2026-12-22-p8-simd-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-22-p8-simd-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-22-p8-simd-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous matrix and image measurements

[2026-12-22 P8 matrix and image operations](2026-12-22-p8-layout/README.md)
compares e2cea97 with fd29f29. It covers AVX2 Gaussian row alignment,
three-channel transposition, SME matrix multiplication on M5 and thread CPU
time during Pipeline measurements. Both release timing gates remain open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-22-p8-layout-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-22-p8-layout-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-22-p8-layout-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 9V45 | [English report](2026-12-22-p8-layout-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-22-p8-layout-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-22-p8-layout-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous pixel operations and PF6 measurements

[2026-12-21 P8 pixel operations and PF6](2026-12-21-p8-pixel/README.md)
compares 6d17148 with a2e1c7f. It covers JET color mapping, floating-point
remap coordinates, bilateral weights, M5 matrix multiplication experiments
and exact half-width nearest preprocessing. Both timing gates remain open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-21-p8-pixel-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-21-p8-pixel-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-21-p8-pixel-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 9V45 | [English report](2026-12-21-p8-pixel-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-21-p8-pixel-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-21-p8-pixel-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous filter and input measurements

[2026-12-21 P8 filters and input](2026-12-21-p8-filters/README.md)
compares 256c6f0 with 3e5687b. It includes the first build 3e6ab23,
two historical controls, separate comparisons for filtering and YUV,
the M5 layout experiment and the outstanding performance checks.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-21-p8-filters-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-21-p8-filters-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-21-p8-filters-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon Platinum 8573C | [English report](2026-12-21-p8-filters-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-21-p8-filters-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-21-p8-filters-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous geometry and video measurements

[2026-12-18 P8 geometry, video and preprocessing](2026-12-18-p8-video/README.md)
compares 12a6998 with aca6f66. It includes the two-plane and packed YUV results,
PF6 padding, pyrUp index generation, the isolated M5 Pipeline repeat and
the remaining Linux filter regressions. Both release timing checks remain open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-18-p8-video-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-18-p8-video-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-18-p8-video-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 9V74 | [English report](2026-12-18-p8-video-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-18-p8-video-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-18-p8-video-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous operator and Pipeline results

[2026-12-18 P8 operator and Pipeline review](2026-12-18-p8-five/README.md) covers byte division,
YUV decoding, projective sampling, F32 scans and AVX2 preprocessing. The review
includes the six-pair regression results and historical checks on two EPYC runners.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-18-p8-five-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-18-p8-five-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-18-p8-five-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon 6973P-C | [English report](2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous Core follow-up

[2026-12-17 P8 performance follow-up](2026-12-17-p8-followup/README.md) compares
`6117e29` with `5aded64` in six pairs per host. Both hosts exceeded
the 8% regression limit. The review covers the ARM64 scan, shared views,
U8 conversion, two earlier candidates and the remaining performance risks.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-17-p8-followup-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-17-p8-followup-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-17-p8-followup-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 9V45 | [English report](2026-12-17-p8-followup-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-17-p8-followup-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-17-p8-followup-linux-x86-64-opencv-upstream-performance.meta.json) |

Use the corrected Pipeline reports for [Apple M5](2026-12-17-p8-followup/g6-final/apple-m5/pipeline-corrected/pipeline.en.md)
and [Linux EPYC](2026-12-17-p8-followup/g6-final/linux-x86-64/pipeline-corrected/pipeline.en.md).
The corrected summaries use the original measurements and preserve the aggregate CSV.

## ARM64 row squares

[2026-12-15 P8 ARM64 follow-up](2026-12-15-p8-arm64/README.md) covers
the single-channel row-square comparison, two full platform runs,
M5 reverse-order measurements and remaining performance risks.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-15-p8-arm64-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-arm64-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-arm64-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon Platinum 8370C | [English report](2026-12-15-p8-arm64-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-arm64-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-arm64-linux-x86-64-opencv-upstream-performance.meta.json) |

## Blocked sum of squares

[2026-12-15 P8 row-square follow-up](2026-12-15-p8-squares/README.md)
compares the new kernel with the first candidate, the previous product
and the original release baseline. The review separates native Linux
hosts and both measurement orders on Apple M5.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-15-p8-squares-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-squares-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-squares-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon Platinum 8370C | [English report](2026-12-15-p8-squares-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-squares-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-squares-linux-x86-64-opencv-upstream-performance.meta.json) |

## Row and contour investigation

[2026-12-15 P8 row reductions](2026-12-15-p8-rows/README.md) records
the first-reference experiment on x86-64, the rejected ARM variant
and the C3 row-square regression on three native Linux machines.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 9V45 | [English report](2026-12-15-p8-rows-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-rows-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-rows-linux-x86-64-opencv-upstream-performance.meta.json) |

## F32 scalar follow-up

[2026-12-15 P8 F32 follow-up](2026-12-15-p8-f32/README.md) covers the
three Linux targets, paired comparisons with the previous product,
the same-binary controls on Apple M5 and the remaining release risks.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-15-p8-f32-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-f32-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-f32-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon 6975P-C | [English report](2026-12-15-p8-f32-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-f32-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-f32-linux-x86-64-opencv-upstream-performance.meta.json) |

## Earlier Core candidate

[2026-12-15 Core tuning](2026-12-15-p8-core/README.md) records the
F32 matrix-versus-scalar regression that prompted the follow-up.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-15-p8-core-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-core-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-core-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon Platinum 8573C | [English report](2026-12-15-p8-core-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-15-p8-core-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-15-p8-core-linux-x86-64-opencv-upstream-performance.meta.json) |

## Before the Core changes

[2026-12-15 P8 Linux and Apple M5 retest](2026-12-15-p8-variance/README.md)
covers paired internal measurements and three Apple Pipeline sessions
with the same product sources as the December 14 retest below.

[2026-12-14 P8 ARM64 and x86 retest](2026-12-14-p8-dispatch/README.md)
tracks ten original regressions and the sixteen Linux cases that prompted
an architecture guard on `8bcf50b`. The report includes the failed pairs
and additional Apple sessions. The performance gate remains open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.meta.json) |
| Linux Intel Xeon Platinum 8573C | [English report](2026-12-14-p8-dispatch-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-dispatch-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-dispatch-linux-x86-64-opencv-upstream-performance.meta.json) |

## Previous follow-up

[2026-12-14 P8 performance follow-up](2026-12-14-p8-recovery/README.md)
compares `554e825` with the original baseline, tracks recurring regressions
from the previous review and records additional Apple M5 diagnostics.
The per-session performance gate remains open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-14-p8-recovery-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-recovery-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-recovery-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 7763 | [English report](2026-12-14-p8-recovery-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-recovery-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-recovery-linux-x86-64-opencv-upstream-performance.meta.json) |

## P8 cross-platform regression investigation

[2026-12-14 review of ten prior regressions](2026-12-14-p8-residual/README.md)
records the measurements for `bb1364a`. This candidate introduced x86 Norm
and affine transform regressions and is retained as rollback evidence.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-14-p8-residual-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-residual-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-residual-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 7763 | [English report](2026-12-14-p8-residual-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-residual-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-residual-linux-x86-64-opencv-upstream-performance.meta.json) |

## Before the performance follow-up

[2026-12-14 P8 candidate review](2026-12-14-p8-candidate/README.md) covers clean
`0216f4a` on both platforms, with three internal pairs, full Auto, forced UI,
forced scalar and three paired hot/streaming Pipeline sessions per host.
The internal regression gates remain open.

| Host | Product Auto | Raw data | Configuration |
| --- | --- | --- | --- |
| Apple M5 | [English report](2026-12-14-p8-candidate-apple-m5-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-candidate-apple-m5-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-candidate-apple-m5-opencv-upstream-performance.meta.json) |
| Linux AMD EPYC 7763 | [English report](2026-12-14-p8-candidate-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](2026-12-14-p8-candidate-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](2026-12-14-p8-candidate-linux-x86-64-opencv-upstream-performance.meta.json) |

## August 2026 NEON snapshot

- [v0.1 NEON hot-kernel product-auto English report](2026-08-06-v0.1-neon-hot-opencv-upstream-performance.en.md)
- [v0.1 NEON hot-kernel product-auto raw CSV](2026-08-06-v0.1-neon-hot-opencv-upstream-performance.csv)
- [v0.1 NEON hot-kernel product-auto run metadata](2026-08-06-v0.1-neon-hot-opencv-upstream-performance.meta.json)

This August snapshot used the NEON hot-kernel candidate. It used product `cvh_auto`
dispatch on Apple M5 with one thread and contains 370 rows. Of these, 369 are
valid and the one expected `UNSUPPORTED` row records that upstream OpenCV has
no single-call BGR-to-NV12 encoder. The clean `adac8bd` cvh snapshot records
geometric means of `0.7901` overall, `0.6434` for Core, and `0.9671` for
Imgproc. Every row records `algorithm_path`, `dispatch_path`, `isa_observed`,
and `kernel_route`; 30 rows selected direct NEON: 10 GEMM, 10 color, 2 resize,
6 Sobel, 1 Scharr, and 1 spatial-gradient case. Against the previous
identical-fingerprint product-auto snapshot, the 334 valid non-target rows
retain `0.9925x` of the normalized OpenCV/CVH geometric mean (a `0.75%`
decrease, within the `1%` gate), while the 151 non-target Imgproc rows improve
to `1.0031x`. The upstream checkout's dirty marker is limited to its
`.gitignore`; the compared OpenCV source commit is `d48bf69`.

## Historical Snapshots

- [2026-12-14 P8 before the long GEMM fix](2026-12-14-p8/README.md).
  The [Apple Auto report](2026-12-14-p8-apple-m5-opencv-upstream-performance.en.md),
  [CSV](2026-12-14-p8-apple-m5-opencv-upstream-performance.csv) and
  [metadata](2026-12-14-p8-apple-m5-opencv-upstream-performance.meta.json)
  accompany both internal runs. The Linux Auto correctness check failed at
  512-square NN GEMM. The incomplete run is retained for diagnosis.

- [2026-08-06 pre-hot-kernel v0.1 RC product-auto report](2026-08-06-v0.1-rc-auto-opencv-upstream-performance.en.md),
  [CSV](2026-08-06-v0.1-rc-auto-opencv-upstream-performance.csv), and
  [metadata](2026-08-06-v0.1-rc-auto-opencv-upstream-performance.meta.json):
  clean `cbd5076` baseline used for the final non-target regression comparison.
- [2026-08-04 v0.1 RC forced-UI English report](2026-08-04-v0.1-rc-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-v0.1-rc-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-v0.1-rc-opencv-upstream-performance.meta.json): this
  diagnostic snapshot excluded direct NEON/AVX2 dispatch and must not be used
  to infer product-auto GEMM performance.
- [2026-08-04 pre-closure English report](2026-08-04-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-opencv-upstream-performance.meta.json)
- [2026-07-25 English report](2026-07-25-opencv-upstream-performance.en.md)
  and its [Chinese translation](2026-07-25-opencv-upstream-performance.md)
- [2026-07-24 report](2026-07-24-opencv-upstream-performance.md)
- [2026-07-23 report](2026-07-23-opencv-upstream-performance.md)

Historical files record the configuration that produced them and are not
rewritten to match later target names or policies.

## Phase 2-P0 Acceleration Snapshots

- [Frozen stable baseline](2026-08-04-phase2-p0-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-opencv-upstream-performance.meta.json):
  26 focused rows before the second-stage operator acceleration.
- [A1 matchTemplate result](2026-08-04-phase2-p0-a1-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a1-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a1-opencv-upstream-performance.meta.json):
  stable evidence after method specialization, squared-window integrals, and
  Universal Intrinsics correlation kernels.
- [A2.1 connected-components result](2026-08-04-phase2-p0-a2-1-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a2-1-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a2-1-opencv-upstream-performance.meta.json):
  stable evidence after row-pointer scanning, compact union-find labels, and
  fused canonical relabel/statistics accumulation.
- [A2 connected-components and contours result](2026-08-04-phase2-p0-a2-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a2-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a2-opencv-upstream-performance.meta.json):
  stable evidence after completing the contour workspace and retrieval-mode
  scan split; this is the accepted A2 snapshot. The full canonical non-target
  noise adjudication is recorded in the implementation plan.
- [A3 point-transform result](2026-08-04-phase2-p0-a3-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a3-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a3-opencv-upstream-performance.meta.json):
  stable evidence after coefficient prepacking, source-channel specialization,
  and continuous point-span traversal.
- [A4 histogram result](2026-08-04-phase2-p0-a4-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a4-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a4-opencv-upstream-performance.meta.json):
  stable evidence after typed row scans, the U8 value-to-bin lookup table,
  local accumulation, and method-specialized contiguous reductions.
- [A5 random-fill result](2026-08-04-phase2-p0-a5-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a5-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a5-opencv-upstream-performance.meta.json):
  stable evidence after the lightweight internal 64-bit engine, hoisted
  distributions, channel-unrolled spans, and typed ROI rows.
- [A6 shape measurement](2026-08-04-phase2-p0-a6-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a6-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a6-opencv-upstream-performance.meta.json):
  stable evidence for the measured-no-optimize decision; candidate shape
  changes below the 20% retention threshold were reverted.
- [A7 final local result](2026-08-04-phase2-p0-a7-opencv-upstream-performance.en.md),
  [CSV](2026-08-04-phase2-p0-a7-opencv-upstream-performance.csv), and
  [metadata](2026-08-04-phase2-p0-a7-opencv-upstream-performance.meta.json):
  final 26/26 stable focused evidence after all local correctness and canonical
  regression gates; Linux x86-64 runtime evidence remains pending.

These focused snapshots use the `PHASE2_P0` filter and do not replace the
full-matrix current snapshot above.

## Retention Rule

New canonical snapshots are written in English and commit the Markdown report,
raw CSV, and metadata together. Rolling `current_*` outputs and unreviewed local
runs remain generated artifacts.
