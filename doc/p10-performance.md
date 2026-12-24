# P10 operator performance

Starting library revision `0802c8c`. Compare the same C++17 Release
configuration on Apple M5 and Linux AMD EPYC 9334 with pinned upstream
OpenCV `d48bf69`. These measurements are separate from the hosted Xeon
snapshot. Keep machine paths and SSH credentials out of the source tree.

| Batch | Target cases in the full comparison | Required reduction in cvh latency | State |
| --- | --- | --- | --- |
| P10.1 | blendLinear U8 C3 with F32 weights | 25% on each host | Passed measurements and tests, [review](https://github.com/zihaomu/cvh/pull/16) |
| P10.2 | Linux U8 BGR to RGB, BGRA and interleaved YUV | 40% per case | Passed measurements and tests |
| P10.3 | Linux U8 C3 linear resize at 0.75, continuous and ROI | 30% per case | Passed measurements and tests |
| P10.4 | F32 bilinear translation with replicate border, C1/C3/C4 | 20% per case on each host | Passed measurements and tests |
| P10.5 | Linux U8 C1 boxFilter 3×3 at 1080p and adaptiveThreshold mean 11×11 | 25% per case | In progress |

## Measurement and acceptance

Use the existing OpenCV comparison binary with `--profile full --impl cvh_auto
--threads 1 --warmup 2 --iters 10 --repeats 5` and its existing per-case
overrides. Keep baseline and candidate executables. Alternate AB, BA, AB on
the same host and CPU policy. For each row compute 100 × (1 − median of the
three paired candidate / baseline cvh times). Check each pair for direction
and repeat noisy or contradictory results. Do not average away a missed case.
OpenCV times provide context. A speedup relative to cvh is a separate metric.

Keep the original tolerances, checksums, forced dispatch and fallback behavior.
Run targeted tests, the affected module, upstream comparisons and CI. Keep
the code small, record rejected experiments and remove unsuccessful kernels.
The independent review and CI apply before merging each batch.

The tables give three paired cvh times in milliseconds in pair order.
OpenCV is the median across the three candidate runs. All runs retain 369
OK rows and one unsupported BGR-to-NV12 encoder (no single-call upstream
reference). A dispatch label of `opencv_ui` records the universal intrinsics
route. The runner reports the ISA as unknown on that route. Linux runs
pin one thread to logical CPU 24 with GCC 13.3. Apple runs use the OS scheduler
and Apple Clang. Both use the default Release target without a native ISA flag.

## P10.1 — blendLinear

The U8 C3 loop now shares weight loads and reciprocals across the channels
of 16 pixels. The first M5 probe (~0.19 ms) lacked protection for signed
weights and very large intermediates. The accepted path returns to the
scalar loop for the remainder of a row when a block has unsafe weights.
Tests cover odd widths, padded ROIs, in-place use with both normal and
negative weights, and dispatch controls. The internal imgproc benchmark
also reports the observed dispatch and kernel route after review.
The imgproc suite and OpenCV contract smoke test passed on both machines.

| Host | Baseline ms | Candidate ms | Reduction | OpenCV ms | Dispatch / observed ISA |
| --- | --- | --- | --- | --- | --- |
| m5 | 0.518621, 0.493004, 0.597100 | 0.237267, 0.236512, 0.245279 | 54.3% | 0.220754 | opencv_ui/unknown |
| x86 | 2.792053, 2.790545, 2.788877 | 0.552229, 0.553675, 0.552879 | 80.2% | 0.856630 | opencv_ui/unknown |

## P10.2 — packed colors and interleaved YUV on EPYC

The first universal-intrinsics shuffle reduced BGR-to-RGB time only 22.0%
(0.1887 to 0.1470 ms), so it was removed. One AVX2 shuffle handles both
channel reordering and alpha insertion. It keeps the final overlap byte
unchanged for in-place RGB and bounds both loads to the row. The YUV
encoder shares expansion, packing and rounding with the existing decoder.

An initial encoder reached 0.579 ms but failed the GCC x86-64-v3 scalar
comparison for BGR (55, 111, 27). Fusing the green product gave 80 instead
of 79. Rounding green first and then accumulating red and blue restored
byte parity. The EPYC sweep checked all 16,777,216 input triples in both
channel orders, both with default x86-64 and x86-64-v3 Release flags.
All four comparisons had zero differing bytes. This checks cvh against
its own scalar path, independently of the upstream contract suite.

| Variant | Baseline ms | Candidate ms | Reduction | OpenCV ms | Dispatch / observed ISA |
| --- | --- | --- | --- | --- | --- |
| BGR2RGB_u8 | 0.188765, 0.188417, 0.188228 | 0.037086, 0.037403, 0.037668 | 80.1% | 0.023963 | avx2/avx2 |
| BGR2BGRA_u8 | 0.430254, 0.431277, 0.430682 | 0.040669, 0.041117, 0.041212 | 90.5% | 0.028913 | avx2/avx2 |
| BGR2YUV_u8 | 2.669782, 2.670575, 2.667912 | 0.578677, 0.579775, 0.579139 | 78.3% | 0.125330 | opencv_ui/unknown |

EPYC passed the imgproc and upstream contract tests. The x86-64-v3 tests
exercise the half-way case, ROI and forced dispatch including in-place RGB.
Despite the gains, BGR-to-YUV still takes about 4.6 times the OpenCV time.

Review of [PR #17](https://github.com/zihaomu/cvh/pull/17) found that
recreating the destination could discard the source in a same-object
3-to-4 channel conversion. A retained Mat header now keeps that allocation
alive. Tests cover U8 and F32 in-place expansion. Explicit FMA in the U8
scalar tail of FMA builds also keeps it aligned with vector code when
implicit contraction is disabled. The full color sweep passed again with
`-march=x86-64-v3 -ffp-contract=off`. The timed paths above used separate
matrices and the default x86-64 target, so neither fix changes their math.

## P10.3 — x86 U8 C3 bilinear resize

Both 640×480 continuous and 641×479 ROI inputs use the existing Q11 maps
at floor(3/4) output dimensions. The AVX2 path precomputes bounded
16-byte source windows for eight consecutive output bytes. Pairwise
products retain the original horizontal truncation and vertical rounding.
Three windows at a time leave a whole-pixel tail for the scalar loop.
Other ratios, narrow inputs and unsupported CPUs keep their previous paths.

The EPYC Release imgproc and upstream contract tests passed. Tests compare
scalar, Auto, UI-only, NEON-only and AVX2-only output for unaligned ROIs,
narrow rows and tails. The x86-64-v3 focused tests passed as well.

| Variant | Baseline ms | Candidate ms | Reduction | OpenCV ms | Dispatch / observed ISA |
| --- | --- | --- | --- | --- | --- |
| linear_0.75_u8c3 | 1.132516, 1.132856, 1.134213 | 0.137875, 0.137879, 0.137754 | 87.8% | 0.267610 | avx2/avx2 |
| linear_0.75_u8c3_roi | 1.365536, 1.367856, 1.364491 | 0.135719, 0.136511, 0.135762 | 90.1% | 0.265526 | avx2/avx2 |

## P10.4 — F32 warpAffine translation

The scanline now uses the existing double-precision bilinear interpolation
loop once per contiguous interior span. Only the borders need per-pixel
coordinate handling. No new ISA branch is involved. Dispatch remains
`scalar`, algorithm `affine_translation_f32_scanline`. This measurement
covers inverse translation (−1.25, +0.75) at 640×480 with replicate border.
It does not establish a speedup for rotations, scaling or shear.

Both ends of the span are clipped to the output. A negative translation
wider than the destination used to extend the left border loop past the
end of a row. Padded-ROI tests now check both guard columns, fractional
sampling and shifts exceeding the width for all three channel counts.
Both hosts passed imgproc and the OpenCV contract smoke tests.

Review also found unsafe coordinate conversion for extreme shifts and an
unclipped U8 border loop. The two paths now share clipping, border iteration
and channel selection. On each host we compared the pinned OpenCV build
with cvh for ten extreme X offsets (including ±2147483646), Y offset 0.25,
replicate and reflect-101 borders. The first row of the 3×2 F32 fixture
matched on each target. The two reference builds themselves can differ
outside the 32-bit grid, so the regression uses offsets that stay outside
the image on both hosts.

The first span implementation reduced M5 C1/C3/C4 time by 87.9/72.1/65.0%
and EPYC by 83.9/64.5/58.0%. We replaced that implementation after boundary
review. In the first M5 run after the fix, C3 produced 0.357, 0.349 and
1.452 ms against 1.888, 2.181 and 1.349 ms. OpenCV in the third candidate
run also rose to 1.716 ms. Because one pair reversed direction, that series
is excluded from acceptance. The table uses a fresh complete series with
the identical binary after local builds finished.

| Host and variant | Baseline ms | Candidate ms | Reduction | OpenCV ms | Dispatch / observed ISA |
| --- | --- | --- | --- | --- | --- |
| m5 C1 | 0.893546, 0.907467, 0.912888 | 0.119708, 0.118433, 0.119204 | 86.9% | 0.456213 | scalar/unknown |
| m5 C3 | 1.198871, 1.242079, 1.251017 | 0.349892, 0.349125, 0.350546 | 71.9% | 0.914488 | scalar/unknown |
| m5 C4 | 1.353067, 1.454604, 1.441379 | 0.466079, 0.463917, 0.499079 | 65.6% | 0.699183 | scalar/unknown |
| x86 C1 | 1.866166, 1.865996, 1.915129 | 0.302054, 0.302412, 0.303208 | 83.8% | 0.933514 | scalar/unknown |
| x86 C3 | 2.495808, 2.499164, 2.518396 | 0.884825, 0.885373, 0.886938 | 64.6% | 1.268246 | scalar/unknown |
| x86 C4 | 2.776452, 2.775056, 2.785113 | 1.167639, 1.166383, 1.168365 | 58.0% | 1.743894 | scalar/unknown |
