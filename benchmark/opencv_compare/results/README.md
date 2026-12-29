# OpenCV Comparison Results

## Current Snapshot

### 2026-12-29 · cvh vs OpenCV 4.14.0-pre

Both hosts compared [cvh `7106b4d`](https://github.com/zihaomu/cvh/commit/7106b4d99eb2831b8705293f7aebc7b2aab490f7)
with [OpenCV `d48bf69`](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
The [README](../../../README.md#performance-vs-opencv) highlights selected
operations. These totals include every valid case. Ratios above 1 favor cvh.

| Full report | Geometric mean | Median | Core · 183 | Imgproc · 186 | cvh faster |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Apple M5 · macOS](2026-12-29-apple-m5-auto-opencv-upstream-performance.en.md) | 1.0237× | 0.8919× | 0.9449× | 1.1075× | 134/369 |
| [EPYC 9334 · Linux](2026-12-29-epyc-9334-auto-opencv-upstream-performance.en.md) | 0.8197× | 0.8539× | 0.7673× | 0.8748× | 109/369 |

| Source runs | Geometric means for runs 1 · 2 · 3 | Paired summary |
| :--- | :--- | :--- |
| [Apple M5 · macOS](2026-12-29-product-auto/apple-m5/) | 1.0167× · 1.0230× · 1.0272× | [CSV](2026-12-29-apple-m5-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-29-apple-m5-auto-opencv-upstream-performance.meta.json) |
| [EPYC 9334 · Linux](2026-12-29-product-auto/epyc-9334/) | 0.8215× · 0.8170× · 0.8202× | [CSV](2026-12-29-epyc-9334-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-29-epyc-9334-auto-opencv-upstream-performance.meta.json) |

The [release review](../../../doc/p11-release.md#p116-publication-decision),
[retained Core runs](2026-12-29-product-auto/retained/stability.en.md)
and [Pipeline results](../../../doc/p11-release.md#v01-measurements)
keep the publication decision separate from this comparison.

See the [P11 regression review](2026-12-25-p11-regressions/README.md)
for the pre-P10 comparison, M5 stability and the failed latency gates.
The [follow-up measurements](2026-12-25-p11-gates/README.md) include
same-binary controls, per-case checksums for the retained Core cases
and a [three-version EPYC comparison](2026-12-25-p11-gates/README.md#epyc-recheck-against-pre-p10).
The two [initial F32 experiments](../../../doc/p11-release.md#rejected-f32-reorder-experiments)
and [five follow-ups](2026-12-25-p11-gates/README.md#isolated-product-experiments)
were rejected. Their results are separate from product measurements.
The [GCC layout study](2026-12-25-p11-layout/README.md) checks which EPYC
regressions persist when identical objects move to different addresses.
The [independent controls](2026-12-25-p11-layout/README.md#odd-size-copy-and-decision)
leave both product changes on hold.
For the December 26–27 candidate studies use the [experimental tree](https://github.com/zihaomu/cvh/tree/f5612bb46a93b3b3053cbe152bc5f8f6ef21f7f8)
and its [Accumulate test fixture](https://github.com/zihaomu/cvh/blob/f5612bb46a93b3b3053cbe152bc5f8f6ef21f7f8/test/imgproc/arithmetic/accumulate_test.cpp)
when following links into candidate source files.
The [December 26 F32 vector candidate](2026-12-26-p11-f32-swap/README.md) improved
swap latency on both platforms. Its internal timing gates remain open.
The [single-case checks](2026-12-26-p11-f32-swap-isolation/README.md)
trace the EPYC adaptive threshold gap to box mean placement and document
remaining M5 full-driver misses.
The [timing attribution study](2026-12-26-p11-attribution/README.md)
compares original binaries with scheduling and layout controls and tests
how prior work, cache pressure and buffer reuse affect Bayer and Accumulate.
See the [paired M5 medians](2026-12-26-p11-attribution/m5-original-summary.md) for the corrected Accumulate ratio.
The [M5 per-call study](2026-12-26-p11-call-checks/m5.md) compares elapsed
and thread CPU times, cycle counts and switch records for Bayer and Accumulate.
The [M5 Accumulate study](2026-12-26-p11-accumulate/README.md) measures
how the input type check and operation dispatch affect cycle counts.
The [C++ Accumulate trials](2026-12-26-p11-accumulate-dispatch/README.md)
compare the two changes on both hosts and preserve the rejected patches.
The [EPYC sparse connected components check](2026-12-26-p11-call-checks/epyc.md)
compares the original Release binaries and controlled kernel positions.
The [merge review](2026-12-27-p11-merge-review/README.md) pairs each
host's earlier F32 swap and Accumulate measurements with a second
independent series and retains the original gate decisions.
The [F32 integration review](2026-12-27-p11-f32-review/README.md)
covers the earlier target timing anomaly and M5 reverse controls.
It quantifies the measured costs for EPYC sparse labeling and pyrUp.
See the [integration decision and buildPyramid rounding note](../../../doc/p11-release.md#integration-decision--december-27).

The [Accumulate controls](2026-12-27-p11-accumulate-controls/README.md)
recheck the four EPYC layout misses and compare same-core and separate-core
load. The proposal stays in draft.

#### How to read the results

- Each host ran the full profile three times with Release builds, one thread
  and `cvh_auto`. Each comparison ran both implementations in the same process.
  The standard cases use two warmups, ten iterations per repeat and five repeats.
  See the [sampling exceptions](../README.md#sampling-policy).
- For each case, divide the best OpenCV time by the best cvh time within a
  run. Select the middle of the three recorded ratios and retain both timings
  from that run. The summary CSV gives its number in `source_run`. Use the
  recorded `speedup` because the displayed millisecond values are rounded.
- Geometric means give each case equal weight, including microbenchmarks.
  The full-suite median is the middle of the 369 case ratios. A cvh win means
  a ratio strictly above 1. Small differences can reflect timing noise.
  These measurements do not predict end-to-end application latency.
- All six runs include 370 cases. Upstream has no single-call BGR-to-NV12
  encoder, so this row remains `UNSUPPORTED` and contributes to no ratio.
  The five random-fill cases use matched distributions with independent streams.
- The 1080p `Canny` example uses a seeded U8 grayscale image, thresholds 50
  and 130, aperture 3 and L1 gradient magnitude. The ten `filter2D` cases use
  a 3×3 cross kernel with replicated borders. Image content and kernel choice
  can materially change the results.

#### Builds and reproduction

- Apple M5 used Apple Clang 21 and upstream OpenCV with Accelerate/LAPACK,
  Carotene and KleidiCV. Its OpenCV dirty flag reflects only a local
  `.gitignore` change. The compiled library reports revision `d48bf69f65`.
- Linux used AMD EPYC 9334, CPU 24, GCC 13.3 and static OpenCV core and
  imgproc without LAPACK. IPP and OpenCL were off on both hosts. The Linux
  OpenCV build came from the pinned source export. Its Git metadata is
  unavailable, so the archived metadata records the observed value and
  the pinned revision separately. Both cvh checkouts reported `7106b4d`
  and matched [580 inputs](2026-12-29-product-auto/compare-inputs.sha256)
  before and after measurement. The December 23 Xeon figures use a different host and build.
- [Reproduce or re-render the comparison](../README.md#reproduce-a-full-snapshot)
  using one source directory per host. The archive normalizes hostnames,
  local paths and line endings and omits unused Markdown output paths.
  All measured CSV fields are preserved. The harness records the numeric
  version `4.14.0` and the pinned OpenCV headers specify the `-pre` suffix.

## Focused performance checks

[2026-12-24 · P10](../../../doc/p10-performance.md) compares five batches
against cvh `0802c8c` on Apple M5 and AMD EPYC 9334. The
[paired measurements](2026-12-24-p10/paired.csv) and
[metadata](2026-12-24-p10/paired.meta.json) cover the 15 targeted host/case
combinations. The [P10.5 retest](2026-12-24-p10/overlap.csv) and
[metadata](2026-12-24-p10/overlap.meta.json) supersede the two filter
rows after the overlapping-ROI fix. These are latency reductions relative to cvh. The December 25 full suite above compares the same two hosts with OpenCV.

## Historical Snapshots

### 2026-12-27 · cvh vs OpenCV 4.14.0-pre

Both hosts compared [cvh `7345410`](https://github.com/zihaomu/cvh/commit/734541064ff85540b724a2a0535fb7a2917bf916)
with [OpenCV `d48bf69`](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
These totals include every valid case. Ratios above 1 favor cvh.

| Full report | Geometric mean | Median | Core · 183 | Imgproc · 186 | cvh faster |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Apple M5 · macOS](2026-12-27-apple-m5-auto-opencv-upstream-performance.en.md) | 1.0317× | 0.9019× | 0.9577× | 1.1101× | 127/369 |
| [EPYC 9334 · Linux](2026-12-27-epyc-9334-auto-opencv-upstream-performance.en.md) | 0.8258× | 0.8353× | 0.7603× | 0.8958× | 112/369 |

| Source runs | Geometric means for runs 1 · 2 · 3 | Paired summary |
| :--- | :--- | :--- |
| [Apple M5 · macOS](2026-12-27-product-auto/apple-m5/) | 1.0238× · 1.0334× · 1.0290× | [CSV](2026-12-27-apple-m5-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-27-apple-m5-auto-opencv-upstream-performance.meta.json) |
| [EPYC 9334 · Linux](2026-12-27-product-auto/epyc-9334/) | 0.8240× · 0.8260× · 0.8259× | [CSV](2026-12-27-epyc-9334-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-27-epyc-9334-auto-opencv-upstream-performance.meta.json) |

The [post-merge internal results](2026-12-27-p11-postmerge/README.md),
[retained Core runs](2026-12-27-product-auto/retained/stability.en.md)
and [Pipeline results](../../../doc/p11-release.md#post-merge-checks)
keep the publication decision separate from this comparison.

### 2026-12-25 · cvh vs OpenCV 4.14.0-pre

Both hosts compared [cvh `5313fc2`](https://github.com/zihaomu/cvh/commit/5313fc211f292899957a362a2f67ade99303a779)
with [OpenCV `d48bf69`](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
These totals include every valid case. Ratios above 1 favor cvh.

| Full report | Geometric mean | Median | Core · 183 | Imgproc · 186 | cvh faster |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Apple M5 · macOS](2026-12-25-apple-m5-auto-opencv-upstream-performance.en.md) | 1.0201× | 0.8904× | 0.9384× | 1.1074× | 127/369 |
| [EPYC 9334 · Linux](2026-12-25-epyc-9334-auto-opencv-upstream-performance.en.md) | 0.8175× | 0.8410× | 0.7581× | 0.8805× | 114/369 |

| Source runs | Geometric means for runs 1 · 2 · 3 | Paired summary |
| :--- | :--- | :--- |
| [Apple M5 · macOS](2026-12-25-product-auto/apple-m5/) | 1.0203× · 1.0222× · 1.0101× | [CSV](2026-12-25-apple-m5-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-25-apple-m5-auto-opencv-upstream-performance.meta.json) |
| [EPYC 9334 · Linux](2026-12-25-product-auto/epyc-9334/) | 0.8170× · 0.8177× · 0.8200× | [CSV](2026-12-25-epyc-9334-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-25-epyc-9334-auto-opencv-upstream-performance.meta.json) |


### 2026-12-23 · cvh vs OpenCV 4.14.0-pre

Both hosts compared [cvh `b878b85`](https://github.com/zihaomu/cvh/commit/b878b853ba47081d1abfd102d9656732e3ee32df)
with [OpenCV `d48bf69`](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
These totals include every valid case. Ratios above 1 favor cvh.

| Full report | Geometric mean | Median | Core · 183 | Imgproc · 186 | cvh faster |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Apple M5 · macOS](2026-12-23-apple-m5-auto-opencv-upstream-performance.en.md) | 1.0013× | 0.8922× | 0.9365× | 1.0695× | 134/369 |
| [Xeon 8573C · Linux](2026-12-23-linux-x86-64-auto-opencv-upstream-performance.en.md) | 0.9452× | 0.9873× | 0.9900× | 0.9031× | 160/369 |

| Source runs | Geometric means for runs 1 · 2 · 3 | Paired summary |
| :--- | :--- | :--- |
| [Apple M5 · macOS](2026-12-23-product-auto/apple-m5/) | 1.0064× · 1.0020× · 1.0045× | [CSV](2026-12-23-apple-m5-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-23-apple-m5-auto-opencv-upstream-performance.meta.json) |
| [Xeon 8573C · Linux](2026-12-23-product-auto/linux-x86-64/) | 0.9427× · 0.9480× · 0.9465× | [CSV](2026-12-23-linux-x86-64-auto-opencv-upstream-performance.csv) · [Metadata](2026-12-23-linux-x86-64-auto-opencv-upstream-performance.meta.json) |

- The [Linux run](https://github.com/zihaomu/cvh/actions/runs/51281792720)
  used GCC 15.2 on a shared Intel Xeon Platinum 8573C runner and the pinned
  static OpenCV core and imgproc build with LAPACK disabled. Both hosts
  disabled IPP and OpenCL. Read each column against its own OpenCV build.
  The per-case algorithm,
  dispatch and observed ISA are recorded separately in the CSVs.

### 2026-08-06 · v0.1 NEON hot kernels

- [v0.1 NEON hot-kernel product-auto English report](2026-08-06-v0.1-neon-hot-opencv-upstream-performance.en.md)
- [v0.1 NEON hot-kernel product-auto raw CSV](2026-08-06-v0.1-neon-hot-opencv-upstream-performance.csv)
- [v0.1 NEON hot-kernel product-auto run metadata](2026-08-06-v0.1-neon-hot-opencv-upstream-performance.meta.json)

This comparison used product `cvh_auto`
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

### Earlier reports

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
