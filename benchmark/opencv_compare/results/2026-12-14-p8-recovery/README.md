# P8 performance follow-up

On Linux, 36 of the 37 previously recurring regressions did not recur
in all three pairs. All 21 flagged U8 Normalize rows and all four flagged
Resize rows stayed within the 8% limit in every pair. On Apple M5 all
three previously flagged reshape cases left the recurring set.

**The performance gate remains open.** Seven Apple rows and three Linux
rows exceeded the limit in every primary pair. The results do not support
an overall speed advantage over OpenCV. This candidate remains unpublished.

## What was measured

Both hosts ran Release builds of clean [554e825](https://github.com/zihaomu/cvh/commit/554e825643dd65e246dff4d14b0035e3d7818fb9)
against [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009),
the same internal baseline as the [previous review](../2026-12-14-p8-candidate/README.md).
The reference for external comparisons was [OpenCV d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
The [CI run](https://github.com/zihaomu/cvh/actions/runs/49263945906) and
[Linux measurement](https://github.com/zihaomu/cvh/actions/runs/49263939108)
used the same cvh revision.

The [Apple environment](apple-m5/environment.txt) records a local OpenCV
`.gitignore` change. The Linux OpenCV checkout contains the build directory.
Its tracked source digest matches the pinned Git index. Both reference
trees retain their dirty flags.
OpenCV build settings differ by host. Compare timings within one host and
one set of paired runs. The previous and current Linux jobs used separate
instances. We compare the case IDs that crossed the threshold, without
attributing differences in absolute time between jobs to a code change.

## Internal performance

The [runner](../../../../scripts/measure_candidate.sh) used one thread,
the stable profile, two warmups, 20 iterations and five repeats. Each pair
measured the baseline (A) and candidate (B) on the same host. Session order
was AB, BA, AB. Each session retained all 920 cases. A row fails if
`candidate_ms / baseline_ms - 1.0 > 0.08` using the median timing from
each binary. Every failed session counts. Recurrence across three sessions
helps prioritize investigation.

| Host | Suite | Cases | Failures 1 / 2 / 3 | Recurring in previous review | Recurring now | In both |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Apple M5 | Core | 716 | 86 / 82 / 51 | 3 | 6 | 0 |
| Apple M5 | Imgproc | 204 | 4 / 15 / 13 | 0 | 1 | 0 |
| Linux x86-64 | Core | 716 | 72 / 11 / 20 | 32 | 2 | 1 |
| Linux x86-64 | Imgproc | 204 | 1 / 1 / 3 | 5 | 1 | 0 |

| Host | Timings and checksums | Three-session medians and ratios | Cases recurring in either review |
| --- | --- | --- | --- |
| Apple M5 | [Raw pairs](apple-m5/internal/) | [All cases](apple-m5/internal-three-sessions.csv) | [Changes](apple-m5/recurring-cases.csv) |
| Linux x86-64 | [Raw pairs](linux-x86-64/internal/) | [All cases](linux-x86-64/internal-three-sessions.csv) | [Changes](linux-x86-64/recurring-cases.csv) |

The summaries give separate medians for each binary and the median of the
three paired ratios. A ratio below one favors the candidate. To reproduce
the previous counts, the comparison tables apply the exact floating-point
expression in [benchmark_report.py](../../../common/benchmark_report.py) to
both archives. For two rows exactly at the decimal boundary, the earlier
supplementary CSV used `ratio > 1.08`. Recomputing gives two crossings
instead of one for Apple 32×32 U8 C1 vconcat and one instead of zero for
Linux 640×480 F32 C1 release/create. Neither changes the recurring set.
The original per-session reports and the published archive are unchanged.

### Targeted cases

Times below are medians in milliseconds. Resize uses 640×480 input at
0.75 scale. The Normalize timings cover Core array normalization, including
both norm reduction and U8 writeback.

| Case | Apple baseline | Apple candidate | Linux baseline | Linux candidate |
| --- | ---: | ---: | ---: | ---: |
| L1 Normalize, 1920×1080 U8 C3, one thread | 11.552735 | 2.008412 | 39.891408 | 2.504646 |
| F32 C1 Nearest | 0.083000 | 0.036042 | 0.352290 | 0.075241 |
| F32 C1 Exact Nearest | 0.050387 | 0.036015 | 0.171328 | 0.072531 |
| U8 C3 Linear | 0.061021 | 0.062248 | 1.534646 | 1.371014 |
| U8 C4 Linear | 0.415790 | 0.307262 | 3.233878 | 3.236971 |

- All 40 U8 Normalize cases and all six F32 nearest-neighbor cases
  stayed within the threshold in both primary series. The U8 conversion
  now computes a 256-entry mapping once for larger inputs. Nearest reuses
  the horizontal map and copies whole pixels, including unaligned data.
- The three previously flagged Apple reshape cases measured 40 ns each.
  One exceeded the limit once. On Linux one of the four previously
  flagged reshape cases exceeded the limit once. No other previously
  flagged Mat lifetime case exceeded the limit in any pair.
- Linux U8 C3 Linear checks the Q11 weights before using a repeating
  interpolation pattern. Gaussian precomputation for pyrDown avoids
  border mapping for interior taps. That case took 1.440 µs on the
  baseline and 1.344 µs on the candidate.

### Remaining regressions and checksum changes

- Apple M5 had three 32×32 U8 C1 Norm rows, two U8 C3 axis-0 maximum
  reductions, one 4096-element F32 C3-to-C4 transform and a 1280×720
  3×3 morphology gradient above the threshold in all three pairs.
  Norm measures a reduction alone. It does not use the Normalize writeback.
- On Apple M5 an additional [BA, AB, BA run](apple-m5/reverse-order/)
  of the same binaries had 22 / 43 / 35 Core failures and 5 / 15 / 7
  Imgproc failures. [Across all six pairs](apple-m5/reverse-order.csv)
  the three small Norm cases, transform and the 1920×1080 C3 reduction
  crossed the threshold every time. No Imgproc case crossed it six times.
  F32 C3 Exact Nearest crossed it in all three additional pairs and none
  of the primary pairs.
- A [separate AB, BA, AB diagnostic](apple-m5/direct/) compared
  [0216f4a](https://github.com/zihaomu/cvh/commit/0216f4aed61afcd2b6c7b47224366728bbe15a59)
  directly to 554e825 on Apple M5 with the same Release settings.
  [All 920 checksums matched](apple-m5/direct.csv). None of the 40 U8
  Normalize, six F32 Nearest or seven reshape rows crossed the threshold
  in any pair. The F32 C3 Exact Nearest median paired ratio was 1.0125.
  This diagnostic had 50 / 34 / 53 Core failures, including five axis-0
  maxima, a small copyTo and sparse findNonZero above 8% in all three.
  Imgproc had 4 / 23 / 5 failures, with none recurring three times.
  This comparison isolates the latest changes and leaves the primary
  baseline and all failures intact.
- [Rejected Apple experiment](apple-m5/rejected-stride/three-sessions.csv).
  Both Release binaries called `Mat::step(0)` inside each vector's row
  loop. A local Clang header overlay on 554e825 cached this value once in
  the U8 min/max branch of `reduce_axis0_u8`. The same Core source ran in
  AB, BA, AB order against unmodified 554e825. The single-thread 1920×1080
  C3 maximum fell from 1.289844 to 0.252123 ms. All 716 checksums matched,
  but the [raw runs](apple-m5/rejected-stride/) had 151 / 34 / 30 failures.
  Five cases crossed the threshold every time, including two F32 C1
  elementwise MAX cases at 1.212× and 1.252× the original time.
  The result warrants isolation of code layout and compiler effects.
  The experimental change is excluded from the candidate.
- Linux still has one recurring case from the previous review, dense
  32×32 U8 findNonZero (paired ratio 1.096). The two newly recurring
  cases are F32 C1 horizontal concatenation at 1920×1080 (1.172) and
  F32 C1 Linear resize at 0.75 scale (1.098). All three kept their
  checksums. Investigate the large copies and Linear sampling separately
  from the nearest-neighbor changes.

The current and previous candidates produced identical checksums across
all 920 internal cases on each architecture. Relative to 5aded64, both
hosts still have six two-plane YUV changes from the limited-range BT.601
correction. Linear sampling changed for U8 C4 on Apple (Q7) and U8 C3 on
Linux (Q11). On Linux, two skinny FP32 GEMM variants retain the changed
rounding from the panel reduction that fixed square-512 cancellation.
All ten GEMM cases passed the upstream check in every comparison mode.

## cvh versus OpenCV

The full single-thread runs include 369 supported cases per mode and the
unsupported BGR-to-NV12 encoder, for which OpenCV lacks a single equivalent
call. The table uses the geometric mean of **OpenCV time / cvh time**.
Here a ratio above one favors cvh. Each row uses the minimum of five
repeats after two warmups, with ten iterations subject to the GEMM work
cap. Square 512 uses one warmup and one timed iteration per repeat.
These runs describe the selected workload on each host.

| Host | Auto | Forced UI | Forced scalar | Direct ISA observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8456](../2026-12-14-p8-recovery-apple-m5-opencv-upstream-performance.en.md) | [0.7322](apple-m5/ui.en.md) | [0.2599](apple-m5/scalar.en.md) | 47 NEON including all 10 GEMM, 322 unknown |
| AMD EPYC 7763 | [0.7213](../2026-12-14-p8-recovery-linux-x86-64-opencv-upstream-performance.en.md) | [0.7153](linux-x86-64/ui.en.md) | [0.2105](linux-x86-64/scalar.en.md) | 10 AVX2 GEMM, 359 unknown |

Neither forced mode reported a direct NEON or AVX2 path. Unknown ISA can
include UI kernels. Use the separate algorithm, dispatch and ISA fields.
Each supported case retains a post-timing probe. See the [upstream
differential tests](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp)
for full-output checks. The OpenCV comparison metadata omits hostnames and
uses relative paths and LF-normalized CSV hashes.

## Model input Pipeline

The Exact normalization contract still uses division. Each session uses
20 warmups, 50 frames per sample, 15 samples and one thread. Streaming
rotates through a 64 MiB ring. The stability count covers six cases, two
cache modes, four implementations and three sessions. Each predicate also
checks the median ratio, confidence interval and the other cache mode.

| Host | Rows above 3% CV | Hot predicates passing | Streaming predicates passing | Data |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 20/144 | PF4, PF6 | PF1, PF5, PF6 | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux x86-64](linux-x86-64/pipeline.en.md) | 4/144 | PF5 | PF5 | [CSV](linux-x86-64/pipeline-aggregate.csv) |

Both aggregates and Markdown reports replayed byte for byte. To repeat,
restore the three session CSVs and their metadata to the relative directory
in each session's `output_csv` and run the
[aggregator](../../../../scripts/report_pipeline_proof.py) as shown in
the [measurement script](../../../../scripts/measure_candidate.sh).
These results support individual predicates only.

### Model input example on Apple M5

[Three samples per configuration](apple-m5/model-input-cost.csv) used
[model_input.cpp](../../../../examples/model_input.cpp), AppleClang 21,
C++17, `-O3 -DNDEBUG` and the two public include directories. Only
`CVH_ENABLE_OPTIMIZATION` changed. Compile plus link time and peak process
RSS are medians from macOS `/usr/bin/time -l`.

| Optimization | Compile + link | Executable bytes | Peak RSS bytes |
| --- | ---: | ---: | ---: |
| On | 1.10 s | 188,360 | 2,932,736 |
| Off | 0.95 s | 170,952 | 2,916,352 |

The caller supplies 460,800 bytes of 640×480 NV12 input and 602,112 bytes
of 224×224 RGB F32 NCHW output. The plan uses 4,704 bytes of prepared
tables, a 16-byte handle and zero temporary workspace bytes. RSS includes
the runtime and process overhead.
