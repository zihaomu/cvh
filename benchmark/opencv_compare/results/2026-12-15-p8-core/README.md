# P8 Core tuning and the F32 regression

**Superseded by the [single-channel follow-up](../2026-12-15-p8-f32/README.md).**
The 640×480 insertion and 32×32 matrix minimum passed every Linux pair.
The Xeon release and create case exceeded the limit in all three.
On Apple M5 two F32 scalar minima regressed in all three direct pairs,
so this revision was rejected as the final candidate.

[Three-platform CI](https://github.com/zihaomu/cvh/actions/runs/49442478147) ·
[Two internal Linux runs](https://github.com/zihaomu/cvh/actions/runs/49442473479) ·
[Full Linux run](https://github.com/zihaomu/cvh/actions/runs/49445777998) ·
[Pre-change measurements](../2026-12-15-p8-variance/README.md)

## What changed

The C3 insert path selects the channel once per row, keeping the
unmodified vectors in registers. Matrix comparisons use the existing
dimension descriptors in place of temporary shape vectors. Creation of
2D matrices sets the two strides after releasing the old layout. The
[tests](../../../../test/core/internal/array_layout_dispatch_test.cpp)
exercise unaligned rows, channel choices, boundaries and dispatch.

## Linux x86-64

Each cell gives the median of paired **candidate time divided by baseline
time**, followed by failures over total pairs. Smaller is faster. The last
column counts all failed pairs for the 15 Norm cases and one transform
from the [architecture rollback](../2026-12-14-p8-residual/README.md).

| Run and CPU | 640×480 C3 insertChannel | 32×32 C1 matrix MIN | 1920×1080 C3 release and create | Norm and transform |
| --- | ---: | ---: | ---: | ---: |
| [Full · Xeon Platinum 8573C](linux-x86-64/tracked.csv) | 0.851 (0/3) | 0.610 (0/3) | 1.155 (3/3) | 2/48 |
| [1 · EPYC 9V74](replica-1/tracked.csv) | 0.809 (0/3) | 0.579 (0/3) | 1.097 (2/3) | 0/48 |
| [2 · EPYC 7763](replica-2/tracked.csv) | 0.795 (0/3) | 0.563 (0/3) | 1.062 (1/3) | 0/48 |

The median times below are in nanoseconds. The ratio of the two medians
can differ from the median of the three paired ratios.

| Run and CPU | insertChannel | Matrix MIN | Release and create |
| --- | ---: | ---: | ---: |
| Full · Xeon Platinum 8573C | 57441 → 47667 | 159 → 97 | 58 → 67 |
| 1 · EPYC 9V74 | 43191 → 34902 | 164 → 95 | 62 → 67 |
| 2 · EPYC 7763 | 37457 → 29767 | 167 → 94 | 64 → 69 |

The Xeon C3 insertion had failed every pair in the pre-change run.
The two EPYC 7763 runs also cover the earlier Norm and transform cases.
CPU models and jobs are separate. On 9V74 the prior columns in the CSV
use the EPYC 7763 run for case identification only. No earlier 9V74
observation was available.

The [release and create benchmark](../../../core_mat_header_benchmark.cpp)
releases the matrix and creates it again without filling its pixels. It
includes allocation and layout work. These timings do not measure writes
to a 1920×1080 frame. The per-pair gate also applies at this scale.

## Apple M5

The primary comparison used [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
as A and [a3b06a7](https://github.com/zihaomu/cvh/commit/a3b06a7f7653f031a34da06d030c711c2a45b244) as B.
We added [three pairs in reverse order](apple-m5/extra/reverse-order/)
using the same executables. The [direct comparison](apple-m5/extra/direct/)
replaced A with the previous [8bcf50b](https://github.com/zihaomu/cvh/commit/8bcf50bb11a296d604a317ccee4f282da9aedf37)
executable in a separate three-pair block. The last column gives the
two direct medians in milliseconds. All MIN cases here have one channel.

| Case | Primary | Both orders | Direct | Direct times (ms) |
| --- | ---: | ---: | ---: | ---: |
| U8 insertChannel 640×480 C3 | 0.610 (0/3) | 0.610 (0/6) | 0.562 (0/3) | 0.029202 → 0.016608 |
| U8 matrix MIN 32×32 | 0.572 (0/3) | 0.571 (0/6) | 0.603 (0/3) | 0.000156 → 0.000094 |
| U8 release and create 1920×1080 C3 | 1.250 (2/3) | 1.245 (4/6) | 0.910 (1/3) | 0.000144 → 0.000137 |
| F32 scalar MIN 640×480 | 1.224 (2/3) | 1.235 (5/6) | 1.136 (3/3) | 0.220302 → 0.249783 |
| F32 scalar MIN 1920×1080 | 1.201 (3/3) | 1.201 (6/6) | 1.127 (3/3) | 1.583775 → 1.785625 |

Both F32 matrix-versus-scalar minima took at least 12% longer by the
paired median in the direct comparison. They were the only direct
regressions that repeated in every pair. The old 37 cases each failed
at most four times out of six. Alternating the 1920×1080 C3 shape and
finding contours also failed at least five pairs against 5aded64.

The sixth Core pair crossed a power-source change. The primary run
was on battery and the direct comparison on AC. All six pairs remain in
the table. An earlier supplemental attempt stopped after one executable
because a shell variable changed the search path. The [unpaired data](apple-m5/interrupted/)
are separate from the complete rerun and excluded from the ratios.

The [primary](apple-m5/cpu.csv) and [supplemental](apple-m5/extra/cpu.csv)
CPU samples had median idle fractions of 77% and
79% across 59 and 63 windows.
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
| Apple | Core | 716 | 84 / 58 / 60 | 2 |
| Apple | Imgproc | 204 | 5 / 5 / 4 | 1 |
| Linux | Core | 716 | 49 / 47 / 44 | 3 |
| Linux | Imgproc | 204 | 8 / 6 / 4 | 0 |
| 1 · EPYC 9V74 | Core | 716 | 23 / 24 / 9 | 2 |
| 1 · EPYC 9V74 | Imgproc | 204 | 0 / 0 / 0 | 0 |
| 2 · EPYC 7763 | Core | 716 | 11 / 58 / 28 | 1 |
| 2 · EPYC 7763 | Imgproc | 204 | 0 / 4 / 2 | 0 |

- Full · Xeon Platinum 8573C · [environment](linux-x86-64/environment.txt) · [raw pairs](linux-x86-64/internal/) · [920 cases](linux-x86-64/cases.csv)
- 1 · EPYC 9V74 · [environment](replica-1/environment.txt) · [raw pairs](replica-1/internal/) · [920 cases](replica-1/cases.csv)
- 2 · EPYC 7763 · [environment](replica-2/environment.txt) · [raw pairs](replica-2/internal/) · [920 cases](replica-2/cases.csv)
- Apple M5 · [environment](apple-m5/environment.txt) · [raw pairs](apple-m5/internal/) · [920 cases](apple-m5/cases.csv)

All 36 paired summaries reproduced their gate decisions. Four Linux
geometric means differed by one unit in the last place on macOS.
All 920 cases per host retained the corresponding side's checksums
and dispatch from the pre-change control. The [known changes](../2026-12-14-p8-dispatch/README.md)
against 5aded64 remain visible in ten Apple and twelve Linux cases.

## Correctness and OpenCV

All six CI jobs passed, including the optimized and unoptimized
upstream checks. All three installed examples ran on Linux, macOS and
Windows. The two NEON-only GEMM checks and the optional HDR fixture
were skipped in the Linux sanitizer run.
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
| Apple M5 | [0.8665](../2026-12-15-p8-core-apple-m5-opencv-upstream-performance.en.md) | [0.7531](apple-m5/ui.en.md) | [0.3262](apple-m5/scalar.en.md) | 322 unknown, 47 NEON |
| Linux Intel Xeon Platinum 8573C | [0.7173](../2026-12-15-p8-core-linux-x86-64-opencv-upstream-performance.en.md) | [0.7145](linux-x86-64/ui.en.md) | [0.3129](linux-x86-64/scalar.en.md) | 359 unknown, 10 AVX2 |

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
| [Apple M5](apple-m5/pipeline.en.md) | 41/144 | PF4, PF6 | PF1, PF2, PF6 | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux Intel Xeon Platinum 8573C](linux-x86-64/pipeline.en.md) | 3/144 | PF5 | None | [CSV](linux-x86-64/pipeline-aggregate.csv) |

The Pipeline aggregate CSVs and reports reproduced byte for byte. For
replay, use the three CSVs and their metadata in the relative directory
recorded in each session's `output_csv` field.

[Build and memory costs](apple-m5/model-input-cost.csv) are medians of
three [model input](../../../../examples/model_input.cpp) builds per
setting on Apple M5 with AppleClang 21, C++17 and `-O3 -DNDEBUG`.
Only `CVH_ENABLE_OPTIMIZATION` varied. Peak RSS is process-wide.

| Optimization | Compile and link (s) | Executable (bytes) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| On | 1.28 | 188,360 | 2,932,736 |
| Off | 1.17 | 170,952 | 2,916,352 |

The caller owns 460,800 input bytes and 602,112 output bytes. The plan
uses a 16-byte handle, 4,704 bytes of tables and zero workspace bytes.
