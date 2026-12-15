# P8 ARM64 single-channel row squares

The primary three pairs on each host passed all tested U8 row
reductions in scope, both F32 masked copy sizes, both patchNaNs sizes
and the contour case. The 1080p C1 slowdown observed on M5 is gone.
The whole-suite 8% gate remains open. The main repeatable misses
include M5 findNonZero and Linux reshape.

[Three-platform CI](https://github.com/zihaomu/cvh/actions/runs/49505834569) ·
[Linux measurements](https://github.com/zihaomu/cvh/actions/runs/49505827166) ·
[First candidate](../2026-12-15-p8-rows/README.md) ·
[Blocked sum of squares and Linux controls](../2026-12-15-p8-squares/README.md)

## The change under test

The [previous revision](https://github.com/zihaomu/cvh/commit/898c8e0647af863e3664a0dab3f6d7aa3eec3379)
fixed the C3 regression on five Linux hosts. Apple M5 still showed a
1080p single-channel slowdown in both run orders. That loop fed every
vector into the same accumulator. [742cfe4](https://github.com/zihaomu/cvh/commit/742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1)
uses two independent accumulators in the ARM64 U8 C1 loop, as in the
existing U8 norm kernel. Their sum stays within the same 32,768-pixel
block bound. Tail handling, the scalar fallback, the three-channel
loop and all x86-64 code are unchanged from 898c8e0.

The M5 Core tests used 716 cases, Release, one thread, stable inputs,
two warmups, 20 iterations and five repeats. A is the baseline and
B is the candidate. The [local probe](apple-m5/apple-squares/cases.csv)
and the [clean comparison](apple-m5/apple-fixed/cases.csv) both used
898c8e0 as A, in AB, BA, AB order. In the first, B is a local build
of the proposed header. In the second, B is the clean 742cfe4 build.
The clean reverse run reused the same two binaries in BA, AB, BA
order. The six-pair baseline result compares 742cfe4 against the original
[5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
in AB, BA, AB, BA, AB, BA order. All comparisons retain the
[8% test](../../../common/benchmark_report.py) for every pair.
Absolute values are median milliseconds. The paired ratio is the
median of B divided by A within each pair. Lower is faster.

| M5 comparison | Image | Threads | Time A → B (ms) | Ratio | Misses |
| --- | --- | --- | ---: | ---: | ---: |
| Local probe | 32×32 | One | 0.000150 → 0.000169 | 1.127 | 2/3 |
| Local probe | 32×32 | Default | 0.000162 → 0.000158 | 0.975 | 1/3 |
| Local probe | 640×480 | One | 0.015660 → 0.010212 | 0.651 | 0/3 |
| Local probe | 640×480 | Default | 0.016994 → 0.010233 | 0.601 | 0/3 |
| Local probe | 1920×1080 | One | 0.157583 → 0.081023 | 0.511 | 0/3 |
| Local probe | 1920×1080 | Default | 0.167971 → 0.081660 | 0.487 | 0/3 |
| Clean comparison | 32×32 | One | 0.000169 → 0.000204 | 1.083 | 2/3 |
| Clean comparison | 32×32 | Default | 0.000169 → 0.000202 | 1.047 | 1/3 |
| Clean comparison | 640×480 | One | 0.017506 → 0.013115 | 0.705 | 0/3 |
| Clean comparison | 640×480 | Default | 0.017477 → 0.012469 | 0.630 | 0/3 |
| Clean comparison | 1920×1080 | One | 0.174796 → 0.089883 | 0.535 | 0/3 |
| Clean comparison | 1920×1080 | Default | 0.197160 → 0.099256 | 0.540 | 0/3 |
| Clean reverse | 32×32 | One | 0.000156 → 0.000173 | 1.085 | 2/3 |
| Clean reverse | 32×32 | Default | 0.000154 → 0.000165 | 1.000 | 1/3 |
| Clean reverse | 640×480 | One | 0.015931 → 0.010252 | 0.614 | 0/3 |
| Clean reverse | 640×480 | Default | 0.016594 → 0.010604 | 0.639 | 0/3 |
| Clean reverse | 1920×1080 | One | 0.168927 → 0.086342 | 0.511 | 0/3 |
| Clean reverse | 1920×1080 | Default | 0.167985 → 0.086163 | 0.488 | 0/3 |
| Baseline, six pairs | 32×32 | One | 0.000321 → 0.000174 | 0.561 | 0/6 |
| Baseline, six pairs | 32×32 | Default | 0.000327 → 0.000171 | 0.556 | 0/6 |
| Baseline, six pairs | 640×480 | One | 0.026298 → 0.010602 | 0.398 | 0/6 |
| Baseline, six pairs | 640×480 | Default | 0.028729 → 0.011125 | 0.392 | 0/6 |
| Baseline, six pairs | 1920×1080 | One | 0.145173 → 0.087742 | 0.605 | 0/6 |
| Baseline, six pairs | 1920×1080 | Default | 0.144322 → 0.088308 | 0.592 | 0/6 |

Across the six clean comparisons with 898c8e0, the 1080p C1 paired
medians were 0.514 for one thread and 0.509 under the project default.
The two 640×480 C1 versions also passed all six pairs. At 32×32 the
fixed setting missed four times and the default setting twice. The
fixed setting's ratio was 1.084. This small-image cost against the
intermediate build remains visible even though all C1 sizes passed
against 5aded64 and the previous product.

CPU idle samples had a median of 67.5% in the clean comparison and
77% in reverse order. The number of Core cases failing three times
fell from 28 to six. Five cases failed all six pairs, including
32×32 convertScaleAbs, two 640×480 findNonZero cases and two 1080p
release and create cases. The same 716 checksums and dispatch paths
were recorded in both builds. Run order and load changed together,
so the timings cannot establish one cause.

- Local probe · [raw data](apple-m5/apple-squares/direct/) · [binaries](apple-m5/apple-squares/binaries.sha256) · [CPU](apple-m5/apple-squares/cpu.csv) · [order](apple-m5/apple-squares/load.txt)
- Clean comparison · [raw data](apple-m5/apple-fixed/direct/) · [binaries](apple-m5/apple-fixed/binaries.sha256) · [CPU](apple-m5/apple-fixed/cpu.csv) · [order](apple-m5/apple-fixed/load.txt)
- Clean reverse · [cases](apple-m5/apple-reverse/cases.csv) · [raw data](apple-m5/apple-reverse/direct/) · [binaries](apple-m5/apple-reverse/binaries.sha256) · [CPU](apple-m5/apple-reverse/cpu.csv) · [order](apple-m5/apple-reverse/load.txt)

## Full measurements

The two primary rows use the [candidate runner](../../../../scripts/measure_candidate.sh)
against 5aded64 with the same internal sampling settings. Each machine
ran three pairs in AB, BA, AB order. The M5 six-pair results include
the three primary pairs. The M5 direct results compare against
[4e86ab1](../2026-12-15-p8-f32/README.md), the product before this round.
The [native Linux comparisons](../2026-12-15-p8-squares/README.md)
against the previous product and the rejected first candidate used
the unchanged x86-64 path at 898c8e0. Host times are kept separate.

Cells below show the median of the case-level paired ratios, followed
by misses over pairs. Row sums and averages cover 20 cases, squares
ten, and C3 extrema eight. Each F32 group covers two sizes. The contour
case uses a 320×240 U8 mask, RETR_LIST and CHAIN_APPROX_SIMPLE.

| Experiment | Sum and average | Row squares | C3 extrema | Masked copy | patchNaNs | Contours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Primary · Apple M5](apple-m5/cases-targets.csv) | 0.310 (0/60) | 0.579 (0/30) | 0.220 (0/24) | 0.106 (0/6) | 0.676 (0/6) | 0.901 (0/3) |
| [Primary · Xeon Platinum 8370C](linux-x86-64/cases-targets.csv) | 0.406 (0/60) | 0.372 (0/30) | 0.453 (0/24) | 0.502 (0/6) | 0.962 (0/6) | 0.519 (0/3) |
| [M5 six · Apple M5](apple-m5/six-targets.csv) | 0.324 (0/120) | 0.598 (1/60) | 0.231 (0/48) | 0.114 (0/12) | 0.691 (0/12) | 0.873 (0/6) |
| [M5 direct · Apple M5](apple-m5/direct-targets.csv) | 0.331 (0/60) | 0.639 (0/30) | 0.208 (0/24) | 0.115 (0/6) | 0.732 (0/6) | 0.748 (0/3) |

| Experiment | 1080p F32 masked copy (ms) | 1080p patchNaNs (ms) | Contours (ms) |
| --- | ---: | ---: | ---: |
| Primary · Apple M5 | 2.203267 → 0.256010 | 0.128125 → 0.091248 | 0.091050 → 0.082246 |
| Primary · Xeon Platinum 8370C | 1.259659 → 0.631877 | 0.268706 → 0.269638 | 0.283065 → 0.146833 |
| M5 six · Apple M5 | 2.211330 → 0.256045 | 0.144421 → 0.102536 | 0.093319 → 0.082318 |
| M5 direct · Apple M5 | 2.210065 → 0.267085 | 0.148152 → 0.109558 | 0.116883 → 0.088960 |

The 1080p U8 C3 Mat timings are in nanoseconds and exclude filling the
image. The [allocator experiment](../2026-12-15-p8-rows/README.md)
isolates first-reference initialization on x86-64. ARM64 still uses
its original ownership code.

| Experiment | Reuse | Alternate shape | Release and create |
| --- | ---: | ---: | ---: |
| [Primary · Apple M5](apple-m5/cases-targets.csv) | 19 → 15 (0/3) | 112 → 140 (2/3) | 125 → 137 (1/3) |
| [Primary · Xeon Platinum 8370C](linux-x86-64/cases-targets.csv) | 16 → 16 (0/3) | 98 → 66 (0/3) | 97 → 69 (0/3) |
| [M5 six · Apple M5](apple-m5/six-targets.csv) | 19 → 15 (0/6) | 116.5 → 141 (4/6) | 124 → 132 (3/6) |
| [M5 direct · Apple M5](apple-m5/direct-targets.csv) | 17 → 17 (1/3) | 154 → 137 (0/3) | 162 → 133 (0/3) |

Linux passed all nine pairs at this shape. The M5 six-pair block
missed on alternating shapes four times and on release and create
three times. Neither operation missed against the previous product
in the three M5 direct pairs. The x86-64 private-storage change
alone saved 1–2 ns in its two isolated EPYC runs. Attributing the
whole Linux gain over the older baseline to that change would
overstate its effect.

| Experiment | 640×480 C3 insertion | Matrix and scalar MIN | 32×32 convertScaleAbs |
| --- | ---: | ---: | ---: |
| Primary · Apple M5 | 0.497 (0/3) | 0.110 (0/9) | 1.341 (3/3) |
| Primary · Xeon Platinum 8370C | 0.878 (0/3) | 0.518 (0/9) | 0.999 (1/3) |
| M5 direct · Apple M5 | 0.908 (0/3) | 0.946 (3/9) | 1.201 (2/3) |

### Whole-suite regression check

| Experiment | Suite | Cases | Misses by pair | Missed all three |
| --- | --- | ---: | --- | ---: |
| [Primary · Apple M5](apple-m5/internal/) | Core | 716 | 52 / 40 / 25 | 2 |
| [Primary · Apple M5](apple-m5/internal/) | Imgproc | 204 | 9 / 4 / 14 | 0 |
| [Primary · Xeon Platinum 8370C](linux-x86-64/internal/) | Core | 716 | 57 / 47 / 19 | 2 |
| [Primary · Xeon Platinum 8370C](linux-x86-64/internal/) | Imgproc | 204 | 1 / 0 / 1 | 0 |

- Primary · Apple M5 · [environment](apple-m5/environment.txt) · [all cases](apple-m5/cases.csv)
- Primary · Xeon Platinum 8370C · [environment](linux-x86-64/environment.txt) · [all cases](linux-x86-64/cases.csv)
- M5 · [six pairs](apple-m5/six.csv) · [reverse order](apple-m5/extra/reverse-order/) · [previous product](apple-m5/extra/direct/) · [direct results](apple-m5/direct.csv)
- M5 primary · [CPU](apple-m5/cpu.csv) · [power](apple-m5/load.txt) · [binaries](apple-m5/binaries.sha256)
- M5 supplemental · [CPU](apple-m5/extra/cpu.csv) · [order](apple-m5/extra/load.txt) · [binaries](apple-m5/extra/binaries.sha256)

On M5, 640×480 C3 row squares under the default setting missed once
in reverse order. The other 59 of 60 row-square pairs passed. U8
row sums and averages, C3 extrema, F32 masked copy, patchNaNs and
contours all passed the six-pair and previous-product comparisons.

The M5 primary runs repeatedly missed on 32×32 convertScaleAbs
and 1080p all-zero findNonZero. They missed five and six times
respectively across both orders. The direct M5 comparison recorded
356, 156 and 238 Core misses, with none in all three runs. Imgproc
had 6, 24 and 55, including repeated 640×480 pyrUp and warpPerspective
misses. The primary Linux runs repeated two 1080p reshape misses,
with paired ratios 1.456 for C1 and 1.472 for C3. Neither primary
Imgproc suite had a case failing all three pairs.

Every candidate checksum matched the previous product on its
platform. The two F32 masked copies changed dispatch from scalar to
UI. Compared with 5aded64, six two-plane conversions and four resizes
still differ on both platforms, along with two Linux GEMMs. All 33
internal summaries reproduced the same decisions. Two Linux Core
geometric means differed by one unit in the last place.

## Upstream validation and timing

The [differential tests](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp)
cover padded and offset views, U8 row totals, F32 byte selection, NaNs,
border contours, holes, repeated label wrapping and exact point order.
The [reference](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8)
was pinned on both systems. The Apple reference has an existing change to
its `.gitignore` and Linux built OpenCV inside its reference checkout.
Both environment records retain source and build digests.

Each comparison ran 370 cases with two warmups, ten iterations and
five repeats under the existing GEMM work cap. The 369 supported
cases have output probes. BGR to NV12 lacks a single-call upstream
encoder. The geometric means below use **OpenCV time divided by cvh
time**. Higher values favor cvh. Unknown means the ISA was unobserved.
The CSV records dispatch separately from the algorithm and ISA.

| Host | Auto | Forced UI | Forced scalar | ISA observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8698](../2026-12-15-p8-arm64-apple-m5-opencv-upstream-performance.en.md) | [0.7567](apple-m5/ui.en.md) | [0.3287](apple-m5/scalar.en.md) | 322 unknown, 47 NEON |
| Linux Intel Xeon Platinum 8370C | [0.7294](../2026-12-15-p8-arm64-linux-x86-64-opencv-upstream-performance.en.md) | [0.7283](linux-x86-64/ui.en.md) | [0.3208](linux-x86-64/scalar.en.md) | 359 unknown, 10 AVX2 |

## Pipeline and example cost

Each host ran PF1–PF6 with Exact normalization, four implementations,
one thread and two cache modes in three sessions. There were 20 warmups,
50 frames per sample, 15 samples and a 64 MiB streaming ring. The
[aggregator](../../../../scripts/report_pipeline_proof.py) checks
stability, speedup, a confidence bound and the other cache mode. Only
the listed cases met all thresholds in the measured environment.

| Host | Rows over 3% CV | Hot passes | Streaming passes | Aggregate |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 121/144 | None | None | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux Intel Xeon Platinum 8370C](linux-x86-64/pipeline.en.md) | 0/144 | PF5 | PF5, PF6 | [CSV](linux-x86-64/pipeline-aggregate.csv) |

The [second M5 block](apple-m5/pipeline-repeat/pipeline.en.md)
used the [same binary](apple-m5/pipeline-repeat/binaries.sha256).
48 of 144 rows exceeded 3% CV. PF5 hot, PF5 streaming and PF6 hot
passed that block. The first result remains primary. The change
in stability limits any general performance claim.
[CPU samples](apple-m5/pipeline-repeat/cpu.csv) and the
[power log](apple-m5/pipeline-repeat/load.txt) accompany the repeat.

All three aggregates and Markdown reports reproduced byte for byte using
the per-session CSVs and metadata in their recorded relative paths.
[Example costs](apple-m5/model-input-cost.csv) are medians of three
[model input](../../../../examples/model_input.cpp) builds per setting
on M5 with AppleClang 21, C++17 and `-O3 -DNDEBUG`. RSS is process-wide.

| Optimization | Compile and link (s) | Executable (bytes) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| On | 1.18 | 188,360 | 2,949,120 |
| Off | 1.04 | 170,952 | 2,916,352 |

The caller owns 460,800 input bytes and 602,112 output bytes. The plan
uses a 16-byte handle, 4,704 bytes of tables and zero workspace bytes.
