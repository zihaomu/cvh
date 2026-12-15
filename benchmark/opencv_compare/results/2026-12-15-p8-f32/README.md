# P8 Linux hotspots and Apple M5 follow-up

**Two of the three Linux targets passed every pair.** Channel insertion
and small matrix minimum met the 8% limit on all three Linux hosts.
Release and create failed five of nine pairs. Relative to the product
immediately before this round its median ratio was close to one on both
direct Linux runs. Two Apple F32 scalar MIN regressions from the
[earlier candidate](../2026-12-15-p8-core/README.md) were resolved.
Other slowdowns remain. Keep the release on hold.

[Three-platform CI](https://github.com/zihaomu/cvh/actions/runs/49448463715) ·
[Two internal Linux runs](https://github.com/zihaomu/cvh/actions/runs/49448468052) ·
[Full Linux run](https://github.com/zihaomu/cvh/actions/runs/49448459190) ·
[Pre-change measurements](../2026-12-15-p8-variance/README.md)

## What changed

The [Core changes](https://github.com/zihaomu/cvh/commit/a3b06a7f7653f031a34da06d030c711c2a45b244)
select a fixed C3 insertion channel per row, compare matrix sizes without
temporary shape vectors and initialize the two active strides for 2D
creation after release. The [follow-up](https://github.com/zihaomu/cvh/commit/4e86ab19535fae4de74cd0790dcace461fdbaba6)
reuses the scalar across a single-channel float row. It preserves
operand order for comparisons, NaNs and signed zeros. The scalar
fallback, supported shapes and upstream tolerances are unchanged.

## Linux x86-64

Each cell gives the median of paired **candidate time divided by baseline
time**, followed by failures over total pairs. Smaller is faster. The last
column counts all failed pairs for the 15 Norm cases and one transform
from the [architecture rollback](../2026-12-14-p8-residual/README.md).

| Run and CPU | 640×480 C3 insertChannel | 32×32 C1 matrix MIN | 1920×1080 C3 release and create | Norm and transform |
| --- | ---: | ---: | ---: | ---: |
| [Full · Xeon 6975P-C](linux-x86-64/tracked.csv) | 0.827 (0/3) | 0.639 (0/3) | 1.083 (2/3) | 8/48 |
| [1 · EPYC 9V74](replica-1/tracked.csv) | 0.805 (0/3) | 0.578 (0/3) | 1.061 (0/3) | 1/48 |
| [2 · Xeon Platinum 8573C](replica-2/tracked.csv) | 0.745 (0/3) | 0.609 (0/3) | 1.145 (3/3) | 1/48 |

The median times below are in nanoseconds. The ratio of the two medians
can differ from the median of the three paired ratios.

| Run and CPU | insertChannel | Matrix MIN | Release and create |
| --- | ---: | ---: | ---: |
| Full · Xeon 6975P-C | 41447 → 34301 | 122 → 79 | 48 → 52 |
| 1 · EPYC 9V74 | 33454 → 27040 | 128 → 74 | 48 → 50 |
| 2 · Xeon Platinum 8573C | 50588 → 37812 | 133 → 81 | 55 → 63 |

The 6975P-C and 9V74 have no matching pre-change controls. In their
tracked CSVs the prior columns refer to the 8573C and 7763 respectively
for case identification. Compare the baseline and candidate on each
machine independently. On the 6975P-C two additional Core cases failed
all three pairs, sparse-tail findNonZero at 640×480 and a single-channel
release and create at 1920×1080.

### Direct Linux comparison

A [separate run](https://github.com/zihaomu/cvh/actions/runs/49451351417)
used 8bcf50b as A, after the ROI fixes but before this round. B was
[f1d1760](https://github.com/zihaomu/cvh/commit/f1d1760b140b498dc32fef163cf4b2074afc5d08).
Its only differences from 4e86ab1 are documentation and an optional
internal baseline input in the manual workflow. Each run compared 920
cases with matching checksums. The last two columns count failures
across each entire suite by pair.

| Run and CPU | C3 insertChannel | Matrix MIN | Release and create | Core | Imgproc |
| --- | ---: | ---: | ---: | --- | --- |
| [1 · EPYC 9V74](direct-1/cases.csv) | 0.805 (0/3) | 0.503 (0/3) | 0.981 (0/3) | 14 / 22 / 16 | 6 / 1 / 3 |
| [2 · Xeon Platinum 8573C](direct-2/cases.csv) | 0.751 (0/3) | 0.560 (0/3) | 0.986 (1/3) | 28 / 30 / 19 | 2 / 2 / 1 |

The [EPYC pairs](direct-1/internal/) measured release and create at
53 → 52 ns and the [Xeon pairs](direct-2/internal/) at 69 → 70 ns.
The target shows no consistent benefit relative to the previous product.
These jobs cannot isolate the cost of a particular earlier change.
On EPYC, patchNaNs at two sizes and 1080p U8 scalar division failed
all three pairs. On Xeon, ten row reductions did so, including U8 C3
sum and average. Check them on the same CPU models before attributing
the differences to the headers.

The [release and create benchmark](../../../core_mat_header_benchmark.cpp)
releases the matrix and creates it again without filling its pixels. It
includes allocation and layout work. These timings do not measure writes
to a 1920×1080 frame. The per-pair gate also applies at this scale.

## Apple M5

The primary comparison used [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
as A and [4e86ab1](https://github.com/zihaomu/cvh/commit/4e86ab19535fae4de74cd0790dcace461fdbaba6) as B.
We added [three pairs in reverse order](apple-m5/extra/reverse-order/)
using the same executables. The [direct comparison](apple-m5/extra/direct/)
replaced A with the previous [8bcf50b](https://github.com/zihaomu/cvh/commit/8bcf50bb11a296d604a317ccee4f282da9aedf37)
executable in a separate three-pair block. The last column gives the
two direct medians in milliseconds. All MIN cases here have one channel.

| Case | Primary | Both orders | Direct | Direct times (ms) |
| --- | ---: | ---: | ---: | ---: |
| U8 insertChannel 640×480 C3 | 0.596 (0/3) | 0.591 (0/6) | 0.565 (0/3) | 0.028171 → 0.015894 |
| U8 matrix MIN 32×32 | 0.554 (0/3) | 0.556 (0/6) | 0.604 (0/3) | 0.000146 → 0.000087 |
| U8 release and create 1920×1080 C3 | 1.296 (3/3) | 1.257 (6/6) | 1.063 (1/3) | 0.000127 → 0.000135 |
| F32 scalar MIN 640×480 | 0.110 (0/3) | 0.112 (0/6) | 0.109 (0/3) | 0.199442 → 0.021881 |
| F32 scalar MIN 1920×1080 | 0.110 (0/3) | 0.110 (0/6) | 0.110 (0/3) | 1.409475 → 0.154415 |

The two scalar MIN cases each took about 11% of their previous time.
All main and supplemental runs used AC power. None of the
[original 37 cases](apple-m5/tracked.csv) failed five or more times.
The counts from zero through four misses were 16, 12, 6, 2 and 1.
Two other cases failed all six pairs against 5aded64. Release and create
had a paired median ratio of 1.257 and 320×240 contour tracing reached
1.246. Against 8bcf50b, the contour ratio was 0.976 with zero misses.
The direct runs exposed two different repeated misses, 32×32 U8
convertScaleAbs (1.335) and 1080p F32 partially masked copy (1.139).

The [pre-commit probe](apple-m5/probe/) is a separate Core diagnostic.
It compared the locally built headers with 8bcf50b. It reproduced the
MIN improvement but recorded 445, 27 and 78 failures, with 13 cases
over the limit in every pair. All 716 checksums matched. Its executable
digests are separate from the clean revision measurements.

### Isolating 2D stride initialization

The [focused run](apple-m5/stride-ab/) and its [reverse order](apple-m5/stride-ab/reverse/)
used the unchanged first three create cases in `append_shape_rows` for
all seven stable shapes. The control used the 4e86ab1 headers with
only `mat_impl.hpp` replaced by the version from 8bcf50b. B used the
complete 4e86ab1 headers. This diagnostic used the same C++17 Release
flags and benchmark measurement code, one thread, 20 warmups, 20,000
iterations and 15 repeats. All 21 case checksums agreed.

At 1920×1080 C3 the release and create medians were 99 → 73.5 ns,
a paired ratio of 0.763 and zero failures in six pairs. Alternating
shapes gave 84 → 90 ns, ratio 1.124 with four failures. More iterations
and a smaller executable change the experiment. The targeted gain
supports keeping the stride change under review. The full results and
the alternating-shape cost still need investigation.

The [primary](apple-m5/cpu.csv) and [supplemental](apple-m5/extra/cpu.csv)
CPU samples had median idle fractions of 77% and
78% across 58 and 59 windows.
[Power readings](apple-m5/load.txt), [supplemental log](apple-m5/extra/load.txt),
[primary binary digests](apple-m5/binaries.sha256) and
[additional digests](apple-m5/extra/binaries.sha256) accompany the
[920 comparisons](apple-m5/comparisons.csv). These observations give
context for variability. They cannot isolate scheduling, frequency or
temperature effects.

## Full internal results

The [runner](../../../../scripts/measure_candidate.sh) used the stable
Release profile on one thread, two warmups, 20 iterations and five
repeats per measurement. Every host ran AB, BA, AB. The extra M5 block
ran BA, AB, BA. The direct comparison used AB, BA, AB.
The [gate](../../../common/benchmark_report.py) checks every pair with
`candidate_ms / baseline_ms - 1.0 > 0.08`. A successful workflow means
that evidence collection finished. Any failed pair keeps this gate open.

| Host | Suite | Cases | Failures in pairs 1 / 2 / 3 | Failed in all three |
| --- | --- | ---: | --- | ---: |
| Apple | Core | 716 | 21 / 34 / 95 | 1 |
| Apple | Imgproc | 204 | 8 / 21 / 1 | 1 |
| Linux | Core | 716 | 11 / 115 / 25 | 2 |
| Linux | Imgproc | 204 | 9 / 3 / 1 | 0 |
| 1 · EPYC 9V74 | Core | 716 | 15 / 10 / 10 | 2 |
| 1 · EPYC 9V74 | Imgproc | 204 | 0 / 2 / 0 | 0 |
| 2 · Xeon Platinum 8573C | Core | 716 | 34 / 32 / 25 | 10 |
| 2 · Xeon Platinum 8573C | Imgproc | 204 | 4 / 4 / 3 | 0 |

- Full · Xeon 6975P-C · [environment](linux-x86-64/environment.txt) · [raw pairs](linux-x86-64/internal/) · [920 cases](linux-x86-64/cases.csv)
- 1 · EPYC 9V74 · [environment](replica-1/environment.txt) · [raw pairs](replica-1/internal/) · [920 cases](replica-1/cases.csv)
- 2 · Xeon Platinum 8573C · [environment](replica-2/environment.txt) · [raw pairs](replica-2/internal/) · [920 cases](replica-2/cases.csv)
- Apple M5 · [environment](apple-m5/environment.txt) · [raw pairs](apple-m5/internal/) · [920 cases](apple-m5/cases.csv)

Replaying 57 internal summaries reproduced every gate decision. Four
Linux Core geometric means differed by one unit in the last place on
macOS. Each platform retained the corresponding pre-change checksums
and dispatch for all 920 cases. Relative to 5aded64 the [known output
differences](../2026-12-14-p8-dispatch/README.md) remain visible in
ten Apple and twelve Linux cases.

## Correctness and OpenCV

All six jobs passed on 4e86ab1. The three installed examples passed on
Windows, Linux and macOS. Both optimization configurations passed the
[upstream tests](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp),
including padded and in-place regions. The Linux sanitizers passed
223 Core and 215 Imgproc tests. Two NEON-only GEMM tests and the
optional HDR fixture were skipped as expected.
Both platforms used [OpenCV d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
The Apple checkout had an existing change to `.gitignore`. Linux built
OpenCV inside its reference checkout. The raw environment records
retain the reference state and source digests.

Each mode ran 370 cases. All 369 cases with a direct upstream equivalent
include output probes. BGR to NV12 lacks a single-call upstream encoder.
These geometric means use **OpenCV time divided by cvh time**, so higher
is faster for cvh. The full profile ran on one thread with two warmups,
ten iterations and five repeats, subject to the GEMM work cap.

| Host | Auto | Forced UI | Forced scalar | ISA observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8683](../2026-12-15-p8-f32-apple-m5-opencv-upstream-performance.en.md) | [0.7571](apple-m5/ui.en.md) | [0.3259](apple-m5/scalar.en.md) | 322 unknown, 47 NEON |
| Linux Intel Xeon 6975P-C | [0.7170](../2026-12-15-p8-f32-linux-x86-64-opencv-upstream-performance.en.md) | [0.7131](linux-x86-64/ui.en.md) | [0.3208](linux-x86-64/scalar.en.md) | 359 unknown, 10 AVX2 |

Unknown means the ISA was unobserved. The CSV records algorithm and
dispatch separately. Neither forced mode reported a direct NEON or AVX2
path. Report metadata omits hostnames, uses relative paths and records
the SHA-256 of each LF-normalized CSV.

## Pipeline and example cost

Each host ran three PF1–PF6 sessions, four implementations per case,
Exact normalization, two cache modes and one thread. Each session used
20 warmups, 50 frames per sample, 15 samples and a 64 MiB streaming ring.
The [aggregator](../../../../scripts/report_pipeline_proof.py) checks
stability, speedup, a confidence bound and the other cache mode. Only
the individual passes listed below are supported on the measured host.

| Host | Rows over 3% CV | Hot passes | Streaming passes | Aggregate |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 25/144 | PF2, PF6 | PF2, PF4, PF6 | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux Intel Xeon 6975P-C](linux-x86-64/pipeline.en.md) | 5/144 | PF5 | PF5, PF6 | [CSV](linux-x86-64/pipeline-aggregate.csv) |

The Pipeline aggregate CSVs and reports reproduced byte for byte. For
replay, use the three CSVs and their metadata in the relative directory
recorded in each session's `output_csv` field.

[Build and memory costs](apple-m5/model-input-cost.csv) are medians of
three [model input](../../../../examples/model_input.cpp) builds per
setting on Apple M5 with AppleClang 21, C++17 and `-O3 -DNDEBUG`.
Only `CVH_ENABLE_OPTIMIZATION` varied. Peak RSS is process-wide.

| Optimization | Compile and link (s) | Executable (bytes) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| On | 1.38 | 188,360 | 2,932,736 |
| Off | 1.14 | 170,952 | 2,916,352 |

The caller owns 460,800 input bytes and 602,112 output bytes. The plan
uses a 16-byte handle, 4,704 bytes of tables and zero workspace bytes.
