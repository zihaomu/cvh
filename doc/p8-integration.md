# P8 selective integration

The [P8 plan and full evidence](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-v0.1-p8-correctness-and-release-plan.md) remain pinned at `0dabec7`.
Start from `8d2cb98` and review correctness, Core, video and geometry, filters,
and prepared model input in dependency order. Each section records one patch.
The PRs carry the review verdict and CI results for each revision.

Each merge requires an independent review of the final diff and passing
platform, header, sanitizer, upstream and consumer checks. Preserve scalar
fallbacks, numeric tolerances, checksums and the exact test inventories.
Keep raw runs, discarded variants and experimental tooling in the archive.
The [G47 performance gates](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-p8-g47.md)
remain open. These patches do not authorize a release.

## 1. Correctness and platform coverage

Preserve parent geometry for nested views and isolated filters. Share the
F32 sampling rule between Resize and Pipeline, clamp extrapolated U8 weights,
and cover implicit scales, padded morphology, BT.601, integer normalization,
x86 extrema and long GEMM reductions. Sources include `1d448e7`, `8a77ed7`,
`107e6e5`, `0216f4a`, `554e825`, `3b13076` and `bb1364a`.

Review caught a U8 min-max tie where rounding an intermediate product
changes 26 to 25. Compare 17- and 256-byte inputs directly with OpenCV
to cover both the scalar conversion and the lookup table. The independent
Pipeline reference also replicates the upper and left edges.

Run `./scripts/ci_headers_all.sh` and `./scripts/ci_x86_correctness.sh`.
The [CI matrix](ci.md) also checks the pinned OpenCV reference with
optimization on and off, installed packages and standalone examples.

## 2. Core arithmetic, data movement and GEMM

Use UI byte division with all 65,536 input pairs checked, bounded U8 row
accumulation, zero-prefix scans and interleaved C3 transposes. Reuse byte
copies for masked F32 pixels. Store contour labels in signed bytes and test
label wrap against upstream. Reuse the existing packed B panels on eligible
Apple SME systems and keep the previous route for tails and forced modes.

The [division and scan results](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g17.md),
[transpose and SME results](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g40.md)
and [ARM transpose results](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g42.md)
describe earlier measured revisions. Test with `cvh_test_core`,
`cvh_test_gemm_isa` and `cvh_test_opencv_contract_smoke`.
Both header inventories require 234 Core tests. Review identified a missing
NEON label in 90-degree rotations. Both directions now report the observed
transpose and flip routes, with forced-mode byte comparisons. GEMM also
refreshes its route when switching from SME to another backend.

Keep the random engine and standard distributions unchanged. Compare
output bytes and subsequent random state between scalar and automatic modes.
Omit the libstdc++ version fork, private x86 reference initialization,
extra dense-run emitter, ARM-specific norm and affine loops, and four-vector
NaN unrolling. The regression cases still exercise these inputs.

## 3. Video input, color and geometry

Reuse chroma terms for adjacent YUV420 rows and support independent
luma and chroma strides. Cover interleaved and packed orders, RGB and BGR,
unaligned buffers, scalar tails and aliasing. Convert floating remap coordinates
in pairs, preserve the fixed-point table for projective C3 samples and guard
the final source loads. Review exposed wraparound at extreme projections.
Saturate both axes before sampling and check constant borders independently
plus reflected borders against OpenCV at ±2³². Index built-in color maps with the input byte.

Check `cvh_test_imgproc` and the pinned differential suite. The header
inventory grows from 215 to 224 Imgproc cases. Benchmark rows record the
observed route. See the archived [video measurements](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g22.md),
[packed decode and projection tests](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g29.md),
[remap and color tables](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g35.md)
and [NEON boundary measurements](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g45.md).

## 4. Edges, filters and template matching

Use bounded integer direction comparisons for Canny and visit weak edges
during tracing. Share neighboring template products and vectorize the Sobel
interior while keeping scalar borders. Reuse a three-row squared-box buffer
and aligned Gaussian storage. Keep bilateral weights limited to the measured
radius-two gray case. Share the upsample index builder between axes.

The exact header inventory covers 231 Imgproc cases. Exercise overflow
bounds, offsets, odd widths, forced dispatch and isolated views with
`cvh_test_imgproc`. Retain the historical Gaussian case names for comparisons
and document their actual 5×5 input in the report.
Review caught narrow horizontal UI tails and stale dispatch diagnostics.
Check widths 12 and 15 and switch filter paths without resetting the probe.
Prior measurements cover [edges and filters](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g29.md),
[bilateral weights](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g35.md),
[aligned Gaussian storage](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g36.md)
and [Sobel](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g44.md).

## 5. Prepared model input

Use one packed traversal for padding, layout, scalar fallback and vector
tails. Keep the AVX2 gather, adjacent-pair and nearest paths, and the NEON
nearest, fractional and exact reductions. Verify both coordinate indices
and the horizontal weight before selecting exact reduction. Each 16-pixel
tile reads 32 or 48 packed pixels from the row. The 3:1 center tap uses
one constant index vector. No plan allocates per-tile descriptors.

The 640×640 Linear coordinate tables occupy 15,360 bytes with 32-bit
integers and floats, down from 29,760 in the [archived candidate](https://github.com/zihaomu/cvh/blob/0dabec7/doc/cvh-p8-g47.md).
Check the byte counts alongside zero run-time allocations, forced dispatch,
bitwise equality, layout, odd tails, wrong tap predicates and ROI coverage.
The comparison CSV includes prepared bytes, candidate and actual kernel names.
The first local ARM64 Release run passed 60 Pipeline tests, the zero-allocation
smoke, the pinned OpenCV differential suite and the quick comparison.

Review identified a float-to-int overflow for extreme finite letterbox
padding. Clamp U8 pads during planning and retain the F32 range. The new
regression covers both padding and exact fits. The direct copy probe also
checks that the CPU route agrees with the reported execution kernel.

Three interleaved M5 Release sessions exposed a PF5 nearest resize regression
at `2fd5cf6`. Median hot p50 rose from 0.129 ms at `264ca38` to 0.144 ms.
Pass the normalization record by value to keep output stores independent of
the mean and standard deviation. This keeps the shared loop and the same
NEON kernel. Check PF1–PF6 with both cache modes and one thread, 20 warmups,
50 iterations and 15 repeats. See [PR #12](https://github.com/zihaomu/cvh/pull/12)
for the retest and variability.
