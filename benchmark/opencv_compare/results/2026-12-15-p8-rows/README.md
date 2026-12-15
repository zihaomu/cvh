# P8 row reductions, masked copies and contours

**Rejected as the release candidate.** Three native Linux machines
reproduced a regression in the U8 C3 sum of row squares. The defect
was visible despite large gains on row sums, averages, extrema,
masked copies and contours. All six correctness jobs passed.
The follow-up changes only the sum-of-squares kernel and its tests.

[Three-platform CI](https://github.com/zihaomu/cvh/actions/runs/49492910620) ·
[Full Linux measurements](https://github.com/zihaomu/cvh/actions/runs/49492906076) ·
[Direct Linux comparisons](https://github.com/zihaomu/cvh/actions/runs/49492916033) ·
[Mat-only comparisons](https://github.com/zihaomu/cvh/actions/runs/49490447333)

## How to read the measurements

The [full runner](../../../../scripts/measure_candidate.sh) compared
[5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
and [57a4df8](https://github.com/zihaomu/cvh/commit/57a4df82078923d44a6730ca8872ab93eaf634d1)
on one machine per platform. Direct pairs compare this round with
[the previous product](../2026-12-15-p8-f32/README.md). Linux used
401ce9c, which has the same product and benchmark code as 4e86ab1.
Apple reused the 4e86ab1 benchmark binaries. Each row represents a
separate experiment. Times from different machines are never pooled.

All full internal suites used Release, one thread, stable inputs, two
warmups, 20 iterations and five repeats. Primary, direct and Mat-only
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

[9c643e1](https://github.com/zihaomu/cvh/commit/9c643e12287d91d866dffefd0caa2574a7e5a4df)
isolates the first reference to new storage on x86-64. Only the exact
standard allocator guarantees a private, newly constructed block.
Custom allocators, shared copies and releases retain atomic operations.
The [ownership regression](../../../../test/core/mat/opencv_compat_test.cpp)
includes a custom allocator lending an already-owned standard block.
The two Mat-only jobs used 401ce9c as A and 9c643e1 as B.

The table compares median times in nanoseconds for 1920×1080 U8 C3.
The [benchmark](../../../core_mat_header_benchmark.cpp) covers allocation
and layout work without filling the frame.

| Experiment | Reuse | Alternate shape | Release and create |
| --- | ---: | ---: | ---: |
| [Primary · Apple M5](apple-m5/cases-targets.csv) | 17 → 15 (0/3) | 123 → 142 (2/3) | 117 → 137 (2/3) |
| [Primary · EPYC 9V45](linux-x86-64/cases-targets.csv) | 12 → 11 (1/3) | 38 → 35 (0/3) | 35 → 36 (0/3) |
| [Mat 1 · EPYC 9V74](allocation-1/cases-targets.csv) | 15 → 16 (0/3) | 52 → 51 (0/3) | 53 → 51 (0/3) |
| [Mat 2 · EPYC 9V74](allocation-2/cases-targets.csv) | 15 → 15 (0/3) | 51 → 50 (0/3) | 52 → 51 (0/3) |
| [Direct 1 · EPYC 9V74](direct-1/cases-targets.csv) | 16 → 15 (0/3) | 51 → 51 (0/3) | 52 → 51 (0/3) |
| [Direct 2 · EPYC 9V74](direct-2/cases-targets.csv) | 19 → 19 (0/3) | 66 → 65 (0/3) | 67 → 66 (0/3) |
| [M5 six · Apple M5](apple-m5/six-targets.csv) | 18 → 16 (1/6) | 124 → 163.5 (5/6) | 119 → 156 (5/6) |
| [M5 direct · Apple M5](apple-m5/direct-targets.csv) | 21 → 19 (1/3) | 169 → 194 (1/3) | 154 → 192 (1/3) |

On the two isolated EPYC 9V74 machines, the median saving for
release and create was 1–2 ns. The two integrated direct runs also
passed all 126 creation comparisons across seven shapes. The size
of this effect limits the claim to these measurements. M5 release
and create and alternating shapes each missed in five of six primary
and reverse pairs. Allocation costs on Apple remain open.

We rejected the all-platform version before committing it. In a
[focused M5 run](diagnostics/apple-initial-ref/) and [reverse order](diagnostics/apple-initial-ref/reverse/),
only the initial reference operation changed. We reused the first
three create cases in `append_shape_rows` for seven stable shapes with
20 warmups, 20,000 iterations and 15 repeats. Alternating shapes took
83.5 → 103.5 ns (6/6) and release and create took 89 → 112.5 ns (5/6).
The ARM path keeps the original reference acquisition.

## Core and Imgproc targets

The U8 row kernels sum exact integers before converting to long double
and reduce C3 minima and maxima once per row. F32 C1 masked copies
reuse four-byte selection and preserve NaN payloads and signed zeros.
The NaN replacement path checks four vectors together. The contour
workspace uses signed bytes for labels from −127 to 127. When already
in the background the scanner can skip eight zero pixels within a row.

Each cell shows the median of the case-level paired time ratios.
Lower is faster. The U8 sum and average group has 20 cases and the
C3 extrema group has eight. The groups include fixed and default
thread settings. Copy and patch each have two F32 sizes. Contours
use a 320×240 U8 mask with RETR_LIST and CHAIN_APPROX_SIMPLE.

| Experiment | Sum and average | C3 extrema | Masked copy | patchNaNs | Contours |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Primary · Apple M5](apple-m5/cases-targets.csv) | 0.328 (0/60) | 0.229 (0/24) | 0.119 (0/6) | 0.707 (0/6) | 0.763 (0/3) |
| [Primary · EPYC 9V45](linux-x86-64/cases-targets.csv) | 0.416 (0/60) | 0.324 (0/24) | 0.332 (0/6) | 0.985 (0/6) | 0.590 (0/3) |
| [Direct 1 · EPYC 9V74](direct-1/cases-targets.csv) | 0.382 (0/60) | 0.361 (0/24) | 0.345 (0/6) | 0.996 (1/6) | 0.587 (0/3) |
| [Direct 2 · EPYC 9V74](direct-2/cases-targets.csv) | 0.381 (0/60) | 0.356 (0/24) | 0.337 (0/6) | 0.970 (0/6) | 0.578 (0/3) |
| [M5 six · Apple M5](apple-m5/six-targets.csv) | 0.332 (0/120) | 0.225 (0/48) | 0.117 (0/12) | 0.678 (1/12) | 0.740 (0/6) |
| [M5 direct · Apple M5](apple-m5/direct-targets.csv) | 0.298 (0/60) | 0.232 (0/24) | 0.128 (0/6) | 0.860 (1/6) | 0.895 (1/3) |

Median times in milliseconds give the absolute cost of three targets.

| Experiment | 1080p F32 masked copy | 1080p patchNaNs | Contours |
| --- | ---: | ---: | ---: |
| Primary · Apple M5 | 2.130942 → 0.249063 | 0.140669 → 0.098090 | 0.113115 → 0.089100 |
| Primary · EPYC 9V45 | 0.768774 → 0.263943 | 0.085423 → 0.086055 | 0.124052 → 0.072326 |
| Direct 1 · EPYC 9V74 | 1.146526 → 0.406713 | 0.092396 → 0.085527 | 0.172248 → 0.100979 |
| Direct 2 · EPYC 9V74 | 1.479182 → 0.501774 | 0.118125 → 0.116184 | 0.223761 → 0.129131 |
| M5 six · Apple M5 | 2.383066 → 0.270656 | 0.175060 → 0.104042 | 0.153278 → 0.126978 |
| M5 direct · Apple M5 | 2.789810 → 0.332179 | 0.178098 → 0.116023 | 0.125977 → 0.112706 |

The four C3 row-square cases cover two image sizes under two
thread settings. The paired median ratios ranged from 1.361 to
1.389 on the direct Linux comparisons (24/24 failures) and from
1.401 to 1.476 on the primary EPYC (12/12 failures). These four
were the only persistent failures on either integrated direct
Linux run. The old square loop still extracted partial results
into long double for each vector. That is the next kernel to test.
The two direct EPYC runs show limited change for patchNaNs.
One M5 direct pair missed the contour threshold.

The following controls track the previous C3 insertion, three MIN cases
and a 32×32 U8 convertScaleAbs. The first two columns cover the work
that motivated the [previous follow-up](../2026-12-15-p8-f32/README.md).

| Experiment | C3 insertion | Matrix and scalar MIN | convertScaleAbs |
| --- | ---: | ---: | ---: |
| Primary · Apple M5 | 0.578 (0/3) | 0.115 (0/9) | 1.307 (2/3) |
| Primary · EPYC 9V45 | 0.863 (0/3) | 0.593 (0/9) | 1.000 (0/3) |
| Direct 1 · EPYC 9V74 | 1.010 (0/3) | 1.003 (1/9) | 1.002 (0/3) |
| Direct 2 · EPYC 9V74 | 0.996 (0/3) | 0.999 (0/9) | 1.001 (0/3) |
| M5 direct · Apple M5 | 1.470 (3/3) | 1.127 (5/9) | 1.117 (2/3) |

## All internal cases

| Experiment | Suite | Cases | Failures by pair | Failed all three |
| --- | --- | ---: | --- | ---: |
| [Primary · Apple M5](apple-m5/internal/) | Core | 716 | 45 / 57 / 189 | 8 |
| [Primary · Apple M5](apple-m5/internal/) | Imgproc | 204 | 1 / 2 / 66 | 0 |
| [Primary · EPYC 9V45](linux-x86-64/internal/) | Core | 716 | 57 / 49 / 52 | 20 |
| [Primary · EPYC 9V45](linux-x86-64/internal/) | Imgproc | 204 | 2 / 2 / 7 | 1 |
| [Mat 1 · EPYC 9V74](allocation-1/internal/) | Core | 716 | 20 / 17 / 24 | 2 |
| [Mat 1 · EPYC 9V74](allocation-1/internal/) | Imgproc | 204 | 1 / 2 / 1 | 0 |
| [Mat 2 · EPYC 9V74](allocation-2/internal/) | Core | 716 | 12 / 9 / 12 | 2 |
| [Mat 2 · EPYC 9V74](allocation-2/internal/) | Imgproc | 204 | 0 / 1 / 2 | 0 |
| [Direct 1 · EPYC 9V74](direct-1/internal/) | Core | 716 | 23 / 17 / 10 | 4 |
| [Direct 1 · EPYC 9V74](direct-1/internal/) | Imgproc | 204 | 6 / 3 / 3 | 0 |
| [Direct 2 · EPYC 9V74](direct-2/internal/) | Core | 716 | 9 / 14 / 4 | 4 |
| [Direct 2 · EPYC 9V74](direct-2/internal/) | Imgproc | 204 | 2 / 0 / 1 | 0 |

- Primary · Apple M5 · [environment](apple-m5/environment.txt) · [all cases](apple-m5/cases.csv)
- Primary · EPYC 9V45 · [environment](linux-x86-64/environment.txt) · [all cases](linux-x86-64/cases.csv)
- Mat 1 · EPYC 9V74 · [environment](allocation-1/environment.txt) · [all cases](allocation-1/cases.csv)
- Mat 2 · EPYC 9V74 · [environment](allocation-2/environment.txt) · [all cases](allocation-2/cases.csv)
- Direct 1 · EPYC 9V74 · [environment](direct-1/environment.txt) · [all cases](direct-1/cases.csv)
- Direct 2 · EPYC 9V74 · [environment](direct-2/environment.txt) · [all cases](direct-2/cases.csv)
- M5 [six pairs](apple-m5/six.csv) · [reverse order](apple-m5/extra/reverse-order/) · [direct pairs](apple-m5/extra/direct/) · [direct results](apple-m5/direct.csv)

An [initial M5 probe](diagnostics/apple-probe/cases.csv) used local
Release binaries before the commit. The 920 checksums agreed with
4e86ab1. Core had 195, 104 and 110 failures. Six small cases and one
default-thread squared sum failed all three. Imgproc had 14, 3 and 16
failures with none recurring three times. The clean runs above provide
the primary evidence.

Five of the eight persistent Apple Core misses involve horizontal
flips. The primary Linux runs include recurring findNonZero and
boundingRect misses. These results keep the suite gate open.

All 920 candidate checksums matched the previous product on each
platform. Relative to 5aded64 the existing differences are six
two-plane color conversions, four resizes and, on Linux, two GEMMs.
The only dispatch changes from the previous product were the two
F32 masked copies moving from scalar to UI. Replaying 60 internal
summaries on M5 preserved every decision. Two Linux Core geometric
means changed by one floating-point unit in the last place.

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
| Apple M5 | [0.8705](../2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.en.md) | [0.7569](apple-m5/ui.en.md) | [0.3302](apple-m5/scalar.en.md) | 322 unknown, 47 NEON |
| Linux AMD EPYC 9V45 | [0.6633](../2026-12-15-p8-rows-linux-x86-64-opencv-upstream-performance.en.md) | [0.6684](linux-x86-64/ui.en.md) | [0.2743](linux-x86-64/scalar.en.md) | 359 unknown, 10 AVX2 |

## Pipeline and example cost

Each host ran PF1–PF6 with Exact normalization, four implementations,
one thread and two cache modes in three sessions. There were 20 warmups,
50 frames per sample, 15 samples and a 64 MiB streaming ring. The
[aggregator](../../../../scripts/report_pipeline_proof.py) checks
stability, speedup, a confidence bound and the other cache mode. Only
the listed cases met all thresholds in the measured environment.

| Host | Rows over 3% CV | Hot passes | Streaming passes | Aggregate |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 103/144 | None | None | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux AMD EPYC 9V45](linux-x86-64/pipeline.en.md) | 36/144 | PF5 | None | [CSV](linux-x86-64/pipeline-aggregate.csv) |

A [second M5 Pipeline block](apple-m5/pipeline-repeat/pipeline.en.md)
used the [same executable](apple-m5/pipeline-repeat/binaries.sha256).
74/144 rows exceeded 3% CV. Only PF5 hot passed, so the two
blocks do not support a stable Apple claim. The first block
remains the primary measurement.

All three aggregates and Markdown reports reproduced byte for byte using
the per-session CSVs and metadata in their recorded relative paths.
[Example costs](apple-m5/model-input-cost.csv) are medians of three
[model input](../../../../examples/model_input.cpp) builds per setting
on M5 with AppleClang 21, C++17 and `-O3 -DNDEBUG`. RSS is process-wide.

| Optimization | Compile and link (s) | Executable (bytes) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| On | 1.20 | 188,360 | 2,949,120 |
| Off | 1.07 | 170,952 | 2,916,352 |

The caller owns 460,800 input bytes and 602,112 output bytes. The plan
uses a 16-byte handle, 4,704 bytes of tables and zero workspace bytes.
