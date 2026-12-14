# P8 performance after restricting two optimizations to ARM64

**The release performance gate remains open.** Nine of the ten original
targets stayed within the 8% slowdown limit in all three primary pairs.
The Apple morphology gradient crossed it once. Outside these targets,
22 Apple and three Linux cases exceeded the limit in every primary pair.

The [previous investigation](../2026-12-14-p8-residual/README.md) found
15 recurring U8 Norm regressions and one recurring affine transform
regression on Linux. Commit [8bcf50b](https://github.com/zihaomu/cvh/commit/8bcf50bb11a296d604a317ccee4f282da9aedf37)
keeps the split accumulators, flat Norm path and fixed-width C3 to C4
transform on ARM64. On x86 the compiler sees the earlier single accumulator,
full row descriptor and general transform. All 16 cases stayed within the
limit in every Linux pair. Their paired median ratios ranged from 0.9902
to 1.0061 on Intel Xeon Platinum 8573C. The earlier regression occurred on
AMD EPYC 7763. Repeat on that processor before drawing a conclusion about
the effect on AMD.

## Ten cases selected before the change

The [554e825 review](../2026-12-14-p8-recovery/README.md) identified these
ten cases on the two hosts. Each originally exceeded 8% in all three pairs.
The time columns are independent medians. The ratio is the median of the
three candidate times divided by their respective baseline times. A ratio
below one favors the candidate. The last column counts failed pairs.

| Host | Case | Baseline ms | Candidate ms | Paired ratio | Over 8% |
| --- | --- | ---: | ---: | ---: | ---: |
| Apple | 32x32C1 L2 norm | 0.000152 | 0.000077 | 0.579 | 0/3 |
| Apple | 32x32C1 L1 norm | 0.000125 | 0.000075 | 0.704 | 0/3 |
| Apple | 32x32C1 INF norm | 0.000056 | 0.000029 | 0.614 | 0/3 |
| Apple | 4096x1 Affine F32 C3 to C4 | 0.010823 | 0.004533 | 0.468 | 0/3 |
| Apple | 640x480C3 Column maximum | 0.248502 | 0.048394 | 0.167 | 0/3 |
| Apple | 1920x1080C3 Column maximum | 1.665992 | 0.358806 | 0.263 | 0/3 |
| Apple | 1280x720 3×3 gradient | 0.729692 | 0.653410 | 0.896 | 1/3 |
| Linux | 1920x1080C1 F32 hconcat | 0.929837 | 0.955391 | 1.027 | 0/3 |
| Linux | 32x32C1 Dense findNonZero | 0.001834 | 0.000828 | 0.444 | 0/3 |
| Linux | 640x480 F32 Linear at 0.75 | 0.937946 | 0.256713 | 0.274 | 0/3 |

The [Apple](apple-m5/tracked-cases.csv) and
[Linux](linux-x86-64/tracked-cases.csv) tables include full identifiers,
checksum changes and failure counts for each revision. The Linux table
also includes the 16 cases that triggered the rollback.

## All internal regression tests

The [runner](../../../../scripts/measure_candidate.sh) compared clean
8bcf50b with [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
on each machine. It used Release, one thread, the stable profile, two
warmups, 20 iterations and five repeats. Primary order was AB, BA, AB,
with A as the baseline. The [gate](../../../common/benchmark_report.py)
checks `candidate_ms / baseline_ms - 1.0 > 0.08` for every pair. Repeated
failures determine which cases to investigate first. Every failed pair
still counts.

| Host | Suite | Cases | Failed in pairs 1 / 2 / 3 | Failed in all three |
| --- | --- | ---: | --- | ---: |
| Apple | Core | 716 | 202 / 159 / 159 | 8 |
| Apple | Imgproc | 204 | 84 / 122 / 82 | 14 |
| Linux | Core | 716 | 20 / 32 / 21 | 3 |
| Linux | Imgproc | 204 | 3 / 1 / 1 | 0 |

- Apple M5 [raw pairs](apple-m5/internal/), [all cases](apple-m5/internal-three-sessions.csv)
  and [recurring cases](apple-m5/recurring-cases.csv). None of the 22 cases
  over the limit in all three pairs also failed all three on bb1364a.
  The Imgproc executables for the two revisions had identical SHA-256
  digests (`4db6b807cde81d5ab2289e16c581802e573e13592751b891e8bc4f9b5438155e`).
  Timing variation limits what we can attribute to the source change.
- Linux [raw pairs](linux-x86-64/internal/), [all cases](linux-x86-64/internal-three-sessions.csv)
  and [recurring cases](linux-x86-64/recurring-cases.csv). The three recurring
  cases were 32×32 U8 matrix minimum (1.165), 1920×1080 C3 Mat release
  and recreate (1.104), and 640×480 C3 channel insertion (1.101). The
  first two take less than 0.2 microseconds each. Channel insertion has
  the largest absolute cost among these three. Check it first.
  The recurring tables compare case membership with bb1364a. Linux jobs
  ran on separate instances. All time ratios use pairs from one machine.

### Apple execution order check

The [extra pairs](apple-m5/reverse-order/) used the same four executables,
in BA, AB, BA order. [All 920 cases](apple-m5/reverse-order.csv) retained
the same checksums per executable. In these three extra
pairs, Core failed 112, 354 and 357 times and Imgproc failed 53, 49 and
116 times. Across the six pairs, four of the original Apple targets
never exceeded 8%. The 32×32 L1 and infinity norms and the 3×3 gradient
exceeded it once each. Both F32 matrix MAX sizes and F32 C3 Exact Nearest
stayed within the limit in all six.

No case failed all six, but 31 Core and six Imgproc cases failed five.
Retest these under lower load, starting with 640×480 C3 mean and standard
deviation, infinity norm of the difference and row average. Their paired
median ratios exceeded 1.30 in both orders.

The original three pairs remain the primary result.

## Correctness and provenance

- [Three-platform CI](https://github.com/zihaomu/cvh/actions/runs/49286438101)
  and [Linux measurement](https://github.com/zihaomu/cvh/actions/runs/49286431997)
  used the same commit as the Apple run. The measurement workflow records
  gate failures and continues to collect data. All six CI jobs passed,
  including the upstream differential checks with optimization on and off.
- The [OpenCV differential suite](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp)
  covers padded images and the C1, C3 and C4 F32 Linear benchmark inputs.
  Resize and the F32 image stages of Pipeline now share the half-pixel
  coordinate and weighting calculations. The gradient, top-hat and
  black-hat paths respect row strides. The original tolerances still apply.
- All 920 internal checksums per host matched bb1364a. Against 5aded64
  both hosts retain the six two-plane YUV changes and three F32 Linear
  changes. U8 Linear differs on C4 for Apple and C3 for Linux. Linux
  also retains the two skinny GEMM changes described in the previous
  investigation.
- Replaying all 18 internal summaries on macOS reproduced every decision.
  Only the Linux Core second-pair geometric mean differed, by one unit
  in the last place. The archived result preserves the Linux value.
- Both hosts used [OpenCV d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
  The [Apple environment](apple-m5/environment.txt) includes the existing
  OpenCV `.gitignore` change. The [Linux build](linux-x86-64/environment.txt)
  used an in-tree OpenCV build directory. Its tracked source digest
  matches the pinned index. Both reference dirty flags are preserved.

## OpenCV comparisons

Each mode ran all 370 cases on one thread. The 369 supported cases include
output probes. BGR to NV12 lacks a single-call upstream encoder. The
geometric means below use **OpenCV time divided by cvh time**, so values
above one favor cvh. Each side uses the best of five repeats with two
warmups and ten iterations, subject to the existing GEMM work cap.

| Host | Auto | Forced UI | Forced scalar | ISA observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8541](../2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.en.md) | [0.7461](apple-m5/ui.en.md) | [0.3326](apple-m5/scalar.en.md) | 322 unknown, 47 NEON |
| Linux Intel Xeon Platinum 8573C | [0.7174](../2026-12-14-p8-dispatch-linux-x86-64-opencv-upstream-performance.en.md) | [0.7128](linux-x86-64/ui.en.md) | [0.3087](linux-x86-64/scalar.en.md) | 359 unknown, 10 AVX2 |

The ten GEMMs reported NEON on Apple and AVX2 on Linux.
Neither forced mode reported a direct NEON or AVX2 path. Unknown entries
may include UI kernels. The CSV records algorithm and dispatch separately
from observed ISA. Metadata uses relative paths, omits hostnames and
hashes LF-normalized CSV.

## Pipeline and model input

Each host ran three sessions of PF1–PF6 in both cache modes with four
implementations, Exact normalization, one thread, 20 warmups, 50 frames
per sample, 15 samples and a 64 MiB streaming ring. The decision for each
case depends on stability, median speedup, confidence interval and the
other cache mode.

| Host | Rows above 3% CV | Hot passes | Streaming passes | Aggregate |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 138/144 | None | None | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Linux Intel Xeon Platinum 8573C](linux-x86-64/pipeline.en.md) | 1/144 | None | PF5 | [CSV](linux-x86-64/pipeline-aggregate.csv) |

Only Linux PF5 in streaming mode passed, with a median speedup of 3.469×
against OpenCV. These results do not establish a general Pipeline speed
advantage.
The aggregate CSVs and reports reproduced byte for byte. To replay, put
each host's three session CSVs and metadata in the relative directory
recorded in `output_csv` and invoke the [aggregator](../../../../scripts/report_pipeline_proof.py)
as shown in the runner.

[Apple build measurements](apple-m5/model-input-cost.csv) are medians of
three builds of [model_input.cpp](../../../../examples/model_input.cpp)
per setting with AppleClang 21, C++17 and `-O3 -DNDEBUG`. Only
`CVH_ENABLE_OPTIMIZATION` varied. Peak RSS comes from `/usr/bin/time -l`.

| Optimization | Compile and link (s) | Executable (bytes) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| On | 1.85 | 188,360 | 2,932,736 |
| Off | 1.45 | 170,952 | 2,932,736 |

The caller owns 460,800 input bytes and 602,112 output bytes. The plan has
a 16-byte handle, 4,704 bytes of tables and zero temporary workspace bytes.
