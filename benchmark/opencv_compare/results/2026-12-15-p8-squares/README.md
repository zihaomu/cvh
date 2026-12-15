# P8 follow-up on row squares, masked copies and contours

The blocked sum of squares resolved the C3 regression on Linux.
On Apple M5 the 1080p C1 default-thread case failed in all six
primary and reverse pairs. This revision is retained for diagnosis.
The follow-up splits the ARM64 C1 accumulation into two independent
chains. The Linux x86-64 path remains unchanged.

[Three-platform CI](https://github.com/zihaomu/cvh/actions/runs/49498931886) ·
[Full Linux measurements](https://github.com/zihaomu/cvh/actions/runs/49498926038) ·
[Direct Linux comparisons](https://github.com/zihaomu/cvh/actions/runs/49498937614) ·
[Isolated row-square comparisons](https://github.com/zihaomu/cvh/actions/runs/49498948658)

## How to read the measurements

The [full runner](../../../../scripts/measure_candidate.sh) compared
[5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
and [898c8e0](https://github.com/zihaomu/cvh/commit/898c8e0647af863e3664a0dab3f6d7aa3eec3379)
on one machine per platform. Direct pairs compare this round with
[the previous product](../2026-12-15-p8-f32/README.md). Linux used
401ce9c, which has the same product and benchmark code as 4e86ab1.
Apple reused the 4e86ab1 benchmark binaries. Each row represents a
separate experiment. Times from different machines are never pooled.

All full internal suites used Release, one thread, stable inputs, two
warmups, 20 iterations and five repeats. Primary, direct and fix
blocks ran AB, BA, AB with the candidate as B. The M5 six-pair view
adds BA, AB, BA using the same four executables. Its
[primary samples](apple-m5/cpu.csv), [supplemental samples](apple-m5/extra/cpu.csv),
[power log](apple-m5/load.txt), [order log](apple-m5/extra/load.txt),
[primary digests](apple-m5/binaries.sha256) and
[supplemental digests](apple-m5/extra/binaries.sha256) are archived.

Each parenthesis gives **failures / pairs**. The
[gate](../../../common/benchmark_report.py) checks every case in
every pair with `candidate_ms / baseline_ms - 1.0 > 0.08`.
Workflow success means data collection finished. The internal
performance gate remains open.

## Mat ownership and creation

The [first candidate](../2026-12-15-p8-rows/README.md) records the
x86-64 allocator experiment and the rejected Apple variant. On x86-64,
only the exact standard allocator initializes the first reference
directly. Custom allocators, shared copies and releases retain atomic
operations. Apple keeps its original ownership code.

The two Linux rows marked **Fix** compare 898c8e0 with the rejected
[57a4df8](https://github.com/zihaomu/cvh/commit/57a4df82078923d44a6730ca8872ab93eaf634d1).
Only the U8 row-square kernel, tests and execution log changed.
Their other operations are controls for timing variation.

The table compares median times in nanoseconds for 1920×1080 U8 C3.
The [benchmark](../../../core_mat_header_benchmark.cpp) covers allocation
and layout work without filling the frame.

| Experiment | Reuse | Alternate shape | Release and create |
| --- | ---: | ---: | ---: |
| [Primary · Apple M5](apple-m5/cases-targets.csv) | 19 → 15 (0/3) | 104 → 131 (2/3) | 119 → 131 (2/3) |
| [Primary · Xeon Platinum 8370C](linux-x86-64/cases-targets.csv) | 16 → 16 (0/3) | 96 → 65 (0/3) | 99 → 67 (0/3) |
| [Fix 1 · EPYC 7763](squares-1/cases-targets.csv) | 19 → 19 (0/3) | 67 → 66 (0/3) | 68 → 67 (0/3) |
| [Fix 2 · EPYC 7763](squares-2/cases-targets.csv) | 19 → 19 (0/3) | 66 → 66 (0/3) | 68 → 67 (0/3) |
| [Direct 1 · Xeon Platinum 8573C](direct-1/cases-targets.csv) | 18 → 18 (1/3) | 71 → 69 (0/3) | 70 → 68 (0/3) |
| [Direct 2 · EPYC 7763](direct-2/cases-targets.csv) | 19 → 19 (0/3) | 77 → 69 (0/3) | 71 → 69 (0/3) |
| [M5 six · Apple M5](apple-m5/six-targets.csv) | 19 → 15 (1/6) | 106 → 141.5 (5/6) | 125 → 136.5 (4/6) |
| [M5 direct · Apple M5](apple-m5/direct-targets.csv) | 15 → 15 (1/3) | 137 → 156 (2/3) | 125 → 117 (0/3) |

Both Linux direct runs passed release and create and alternating
shapes at this size. The two-nanosecond change in median release
and create on each direct host is small. Neither the Apple primary
nor the reverse block clears the per-pair gate for creation.
Alternating shapes remain a concern in the M5 direct comparison.

## Core and Imgproc targets

The U8 row kernels sum exact integers before converting to long double
and reduce C3 minima and maxima once per row. Sum of squares uses
per-channel vector accumulators for at most 32,768 pixels at a time.
Even an all-255 block fits in 32 bits. Completed blocks and the
scalar tail accumulate into 64-bit integers. Tests cover 32,767,
32,768, 32,769 and 66,561 columns, including totals above 2³². F32 C1 masked copies
reuse four-byte selection and preserve NaN payloads and signed zeros.
The NaN replacement path checks four vectors together. The contour
workspace uses signed bytes for labels from −127 to 127. When already
in the background the scanner can skip eight zero pixels within a row.

Each cell shows the median of the case-level paired time ratios.
Lower is faster. The U8 sum and average group has 20 cases and the
C3 extrema group has eight. Row squares cover ten cases. The groups include fixed and default
thread settings. Copy and patch each have two F32 sizes. Contours
use a 320×240 U8 mask with RETR_LIST and CHAIN_APPROX_SIMPLE.

| Experiment | Sum and average | Row squares | C3 extrema | Masked copy | patchNaNs | Contours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Primary · Apple M5](apple-m5/cases-targets.csv) | 0.337 (4/60) | 0.668 (6/30) | 0.197 (0/24) | 0.117 (0/6) | 0.713 (0/6) | 0.873 (0/3) |
| [Primary · Xeon Platinum 8370C](linux-x86-64/cases-targets.csv) | 0.410 (0/60) | 0.382 (0/30) | 0.480 (0/24) | 0.555 (0/6) | 0.909 (1/6) | 0.518 (0/3) |
| [Fix 1 · EPYC 7763](squares-1/cases-targets.csv) | 0.704 (0/60) | 0.182 (0/30) | 0.998 (0/24) | 0.992 (1/6) | 0.981 (1/6) | 0.997 (0/3) |
| [Fix 2 · EPYC 7763](squares-2/cases-targets.csv) | 0.709 (0/60) | 0.181 (0/30) | 0.999 (0/24) | 1.007 (0/6) | 0.977 (0/6) | 0.999 (0/3) |
| [Direct 1 · Xeon Platinum 8573C](direct-1/cases-targets.csv) | 0.488 (0/60) | 0.458 (0/30) | 0.422 (0/24) | 0.483 (0/6) | 0.982 (0/6) | 0.526 (0/3) |
| [Direct 2 · EPYC 7763](direct-2/cases-targets.csv) | 0.349 (0/60) | 0.260 (0/30) | 0.305 (0/24) | 0.362 (0/6) | 1.038 (1/6) | 0.526 (0/3) |
| [M5 six · Apple M5](apple-m5/six-targets.csv) | 0.333 (4/120) | 0.669 (12/60) | 0.214 (0/48) | 0.113 (0/12) | 0.711 (0/12) | 0.873 (0/6) |
| [M5 direct · Apple M5](apple-m5/direct-targets.csv) | 0.328 (0/60) | 0.707 (6/30) | 0.213 (0/24) | 0.115 (0/6) | 0.715 (0/6) | 0.776 (0/3) |

Median times in milliseconds give the absolute cost of three targets.

| Experiment | 1080p F32 masked copy | 1080p patchNaNs | Contours |
| --- | ---: | ---: | ---: |
| Primary · Apple M5 | 2.132281 → 0.254154 | 0.140735 → 0.091517 | 0.091210 → 0.080300 |
| Primary · Xeon Platinum 8370C | 1.262661 → 0.705873 | 0.301941 → 0.303677 | 0.283144 → 0.146524 |
| Fix 1 · EPYC 7763 | 0.482804 → 0.498034 | 0.143181 → 0.142493 | 0.120614 → 0.120300 |
| Fix 2 · EPYC 7763 | 0.489731 → 0.495085 | 0.141863 → 0.142418 | 0.120429 → 0.120531 |
| Direct 1 · Xeon Platinum 8573C | 1.253119 → 0.632411 | 0.259718 → 0.266412 | 0.242844 → 0.127659 |
| Direct 2 · EPYC 7763 | 1.315211 → 0.480232 | 0.140926 → 0.140430 | 0.229508 → 0.120724 |
| M5 six · Apple M5 | 2.146621 → 0.254479 | 0.135798 → 0.092248 | 0.089524 → 0.079359 |
| M5 direct · Apple M5 | 2.125179 → 0.247015 | 0.135854 → 0.094258 | 0.112221 → 0.085304 |

The four C3 cases that had failed on three Linux hosts cleared
the limit on all five native hosts here. The two EPYC Fix runs
gave paired median ratios of 0.181–0.203 against the first candidate.
On the Direct runs they ranged from 0.458 to 0.466 on Xeon 8573C
and from 0.259 to 0.295 on EPYC 7763. The two EPYC Fix runs had
identical checksums and dispatch paths on all 920 cases.

### M5 single-channel investigation

A separate [three-pair Core experiment](apple-m5/apple-squares/cases.csv)
compares 57a4df8 with 898c8e0 in AB, BA, AB order. The original
[executables](apple-m5/apple-squares/binaries.sha256) were reused.
All 716 checksums and dispatch paths agreed. The [raw runs](apple-m5/apple-squares/direct/),
[CPU samples](apple-m5/apple-squares/cpu.csv) and [timing log](apple-m5/apple-squares/load.txt)
record the same sampling settings as the main runs.

At 1080p, median time rose from 0.139621 to 0.167654 ms for one thread
and from 0.135123 to 0.164513 ms under the project default. Each
setting missed in two of three pairs. Both settings also missed all
three comparisons with the previous product. The 32×32 and 640×480
C1 cases passed all pairs against 57a4df8.

The median M5 idle fraction was 77% in the primary measurement,
79% in reverse order and 80% in the direct comparison. The primary
window includes compilation. The default-thread issue persisted in
the quieter reverse window. The loop uses a single dependent
accumulator for C1, whereas C3 has three independent accumulators.

The following controls track the previous C3 insertion, three MIN cases
and a 32×32 U8 convertScaleAbs. The first two columns cover the work
that motivated the [previous follow-up](../2026-12-15-p8-f32/README.md).

| Experiment | C3 insertion | Matrix and scalar MIN | convertScaleAbs |
| --- | ---: | ---: | ---: |
| Primary · Apple M5 | 0.571 (0/3) | 0.114 (1/9) | 0.855 (1/3) |
| Primary · Xeon Platinum 8370C | 0.897 (0/3) | 0.520 (0/9) | 1.001 (0/3) |
| Fix 1 · EPYC 7763 | 1.017 (0/3) | 1.004 (1/9) | 1.000 (0/3) |
| Fix 2 · EPYC 7763 | 1.009 (0/3) | 0.997 (0/9) | 1.001 (0/3) |
| Direct 1 · Xeon Platinum 8573C | 0.997 (0/3) | 1.000 (0/9) | 1.006 (0/3) |
| Direct 2 · EPYC 7763 | 0.979 (0/3) | 0.997 (1/9) | 1.001 (0/3) |
| M5 direct · Apple M5 | 0.972 (0/3) | 1.002 (1/9) | 0.757 (0/3) |

## All internal cases

| Experiment | Suite | Cases | Failures by pair | Failed all three |
| --- | --- | ---: | --- | ---: |
| [Primary · Apple M5](apple-m5/internal/) | Core | 716 | 102 / 46 / 85 | 2 |
| [Primary · Apple M5](apple-m5/internal/) | Imgproc | 204 | 4 / 72 / 13 | 0 |
| [Primary · Xeon Platinum 8370C](linux-x86-64/internal/) | Core | 716 | 26 / 14 / 79 | 4 |
| [Primary · Xeon Platinum 8370C](linux-x86-64/internal/) | Imgproc | 204 | 0 / 4 / 1 | 0 |
| [Fix 1 · EPYC 7763](squares-1/internal/) | Core | 716 | 35 / 33 / 28 | 1 |
| [Fix 1 · EPYC 7763](squares-1/internal/) | Imgproc | 204 | 2 / 6 / 4 | 1 |
| [Fix 2 · EPYC 7763](squares-2/internal/) | Core | 716 | 20 / 22 / 17 | 0 |
| [Fix 2 · EPYC 7763](squares-2/internal/) | Imgproc | 204 | 1 / 2 / 0 | 0 |
| [Direct 1 · Xeon Platinum 8573C](direct-1/internal/) | Core | 716 | 8 / 16 / 30 | 1 |
| [Direct 1 · Xeon Platinum 8573C](direct-1/internal/) | Imgproc | 204 | 3 / 1 / 6 | 0 |
| [Direct 2 · EPYC 7763](direct-2/internal/) | Core | 716 | 49 / 77 / 21 | 3 |
| [Direct 2 · EPYC 7763](direct-2/internal/) | Imgproc | 204 | 7 / 8 / 5 | 3 |

- Primary · Apple M5 · [environment](apple-m5/environment.txt) · [all cases](apple-m5/cases.csv)
- Primary · Xeon Platinum 8370C · [environment](linux-x86-64/environment.txt) · [all cases](linux-x86-64/cases.csv)
- Fix 1 · EPYC 7763 · [environment](squares-1/environment.txt) · [all cases](squares-1/cases.csv)
- Fix 2 · EPYC 7763 · [environment](squares-2/environment.txt) · [all cases](squares-2/cases.csv)
- Direct 1 · Xeon Platinum 8573C · [environment](direct-1/environment.txt) · [all cases](direct-1/cases.csv)
- Direct 2 · EPYC 7763 · [environment](direct-2/environment.txt) · [all cases](direct-2/cases.csv)
- M5 [six pairs](apple-m5/six.csv) · [reverse order](apple-m5/extra/reverse-order/) · [direct pairs](apple-m5/extra/direct/) · [direct results](apple-m5/direct.csv)

The Xeon 8370C primary runs repeated three reshape misses and a
small ROI copy miss. The Xeon 8573C direct run repeated a 1080p C3
transpose miss. The direct EPYC repeated three sqrBoxFilter misses
and two reshape misses. One of its six patchNaNs pairs missed.
Neither Apple nor Linux passed the full internal gate.

All candidate checksums matched the previous product. Both F32
masked copies changed from scalar to UI relative to that product.
The full baseline retains ten known differences on M5 (six two-plane
conversions and four resizes) and twelve on Linux (also two GEMMs).
All 51 replayed internal summaries yielded identical decisions.
Two Linux geometric means differed by one unit in the last place.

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
| Apple M5 | [0.8664](../2026-12-15-p8-squares-apple-m5-opencv-upstream-performance.en.md) | [0.7588](apple-m5/ui.en.md) | [0.3306](apple-m5/scalar.en.md) | 322 unknown, 47 NEON |
| Linux Intel Xeon Platinum 8370C | [0.7294](../2026-12-15-p8-squares-linux-x86-64-opencv-upstream-performance.en.md) | [0.7334](linux-x86-64/ui.en.md) | [0.3173](linux-x86-64/scalar.en.md) | 359 unknown, 10 AVX2 |

## Pipeline and example cost

Each host ran PF1–PF6 with Exact normalization, four implementations,
one thread and two cache modes in three sessions. There were 20 warmups,
50 frames per sample, 15 samples and a 64 MiB streaming ring. The
[aggregator](../../../../scripts/report_pipeline_proof.py) checks
stability, speedup, a confidence bound and the other cache mode. Only
the listed cases met all thresholds in the measured environment.

| Host | Rows over 3% CV | Hot passes | Streaming passes | Aggregate |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 21/144 | PF4, PF5, PF6 | PF2, PF4, PF5, PF6 | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux Intel Xeon Platinum 8370C](linux-x86-64/pipeline.en.md) | 2/144 | PF5 | PF5, PF6 | [CSV](linux-x86-64/pipeline-aggregate.csv) |

Both aggregates and Markdown reports reproduced byte for byte using
the per-session CSVs and metadata in their recorded relative paths.
[Example costs](apple-m5/model-input-cost.csv) are medians of three
[model input](../../../../examples/model_input.cpp) builds per setting
on M5 with AppleClang 21, C++17 and `-O3 -DNDEBUG`. RSS is process-wide.

| Optimization | Compile and link (s) | Executable (bytes) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| On | 1.40 | 188,360 | 2,949,120 |
| Off | 1.15 | 170,952 | 2,916,352 |

The caller owns 460,800 input bytes and 602,112 output bytes. The plan
uses a 16-byte handle, 4,704 bytes of tables and zero workspace bytes.
