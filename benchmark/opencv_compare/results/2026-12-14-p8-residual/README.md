# P8 follow-up on ten recurring regressions

All seven Apple cases tracked from the previous review stayed within the
8% slowdown limit in all six pairs. The three Linux cases left the recurring
set. Horizontal concatenation still failed twice. A new group of 15 Linux
U8 Norm cases and one F32 affine transform failed in all three pairs.
**This version was rejected for x86.** Its ARM64 changes need separate
dispatch guards before another release decision.

**The release performance gate remains open.** The case lists below record
every failed pair, including the high-variance Apple runs. The OpenCV and
Pipeline data do not support a general speed advantage.

## Scope and reproducibility

Both hosts compared the clean [bb1364a candidate](https://github.com/zihaomu/cvh/commit/bb1364a4573d62f1fce1e03494afd733f15823f2)
against [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009).
This is the same internal reference as the [previous review](../2026-12-14-p8-recovery/README.md).
The ten tracked rows were chosen before testing from cases that exceeded
the 8% limit in every pair in that review. An older case can improve at
the same time as other cases cross the limit.

- [Platform CI](https://github.com/zihaomu/cvh/actions/runs/49278427470)
  and [Linux measurements](https://github.com/zihaomu/cvh/actions/runs/49278414356)
  use the same candidate. No release tag is associated with these results.
- Both use [OpenCV d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
  The [Apple environment](apple-m5/environment.txt) records the existing
  local OpenCV `.gitignore` change. The Linux OpenCV build directory was inside the
  checkout. The tracked source digest matches the pinned index.
  Both reference dirty flags are retained. Compare each pair on its own
  machine. The earlier and current Linux jobs ran on separate instances.
- The [runner](../../../../scripts/measure_candidate.sh) uses one thread,
  Release builds, the stable profile, two warmups, 20 iterations and five
  repeats for each internal case. The primary order is AB, BA, AB with
  A as the baseline. Each pair has 716 Core and 204 Imgproc rows.
  The [original test](../../../common/benchmark_report.py) evaluates
  `candidate_ms / baseline_ms - 1.0 > 0.08` from the median time of each
  binary. An isolated failure still fails its session.
  Recomputing the Linux third Core session on macOS reproduced all failure
  counts and case decisions. Its geometric mean differed by one unit in
  the last place (1.316840538629498 versus 1.3168405386294981). The
  original Linux value is retained.

## Tracked cases

Times are medians of three runs on each side, in milliseconds. The crossing
count uses individual pairs. Values below one in the internal ratio CSVs
favor cvh's candidate.

| Host | Case | Baseline ms | Candidate ms | Crossings |
| --- | --- | ---: | ---: | ---: |
| Apple | 32×32 U8 Inf Norm | 0.000031 | 0.000025 | 0/3 |
| Apple | 32×32 U8 L1 Norm | 0.000069 | 0.000065 | 0/3 |
| Apple | 32×32 U8 L2 Norm | 0.000085 | 0.000065 | 0/3 |
| Apple | 640×480 U8 C3 column maximum | 0.190769 | 0.033981 | 0/3 |
| Apple | 1920×1080 U8 C3 column maximum | 1.244425 | 0.280471 | 0/3 |
| Apple | 4096 F32 C3 to C4 affine transform | 0.008267 | 0.003594 | 0/3 |
| Apple | 1280×720 U8 C1 morphology gradient | 0.619102 | 0.497235 | 0/3 |
| Linux | 32×32 U8 dense findNonZero | 0.002313 | 0.000847 | 0/3 |
| Linux | 1920×1080 F32 C1 hconcat | 0.579197 | 0.670480 | 2/3 |
| Linux | 640×480 F32 C1 Linear resize at 0.75 | 0.805257 | 0.245218 | 0/3 |

The U8 extrema loop reads the input row stride once, and floating-point
elementwise operations traverse the full interleaved row. U8 norms use
independent accumulators. Dense U8 findNonZero emits contiguous runs of
points. The affine F32 transform uses a fixed output width for C3 to C4.
The two-input hconcat reuses row strides. These are implementation changes.
The tables compare all changes since 5aded64 together.

## Full internal results

| Host | Suite | Failed rows in pairs 1 / 2 / 3 | Recurring now | Also recurring last time |
| --- | --- | --- | ---: | ---: |
| Apple M5 | Core | 52 / 102 / 453 | 7 | 0 |
| Apple M5 | Imgproc | 6 / 44 / 25 | 1 | 0 |
| Linux | Core | 50 / 42 / 54 | 23 | 0 |
| Linux | Imgproc | 2 / 2 / 1 | 0 | 0 |

| Host | Full timings | Per-case medians | Recurring cases across the two reviews |
| --- | --- | --- | --- |
| Apple M5 | [Raw pairs](apple-m5/internal/) | [CSV](apple-m5/internal-three-sessions.csv) | [CSV](apple-m5/recurring-cases.csv) |
| Linux x86-64 | [Raw pairs](linux-x86-64/internal/) | [CSV](linux-x86-64/internal-three-sessions.csv) | [CSV](linux-x86-64/recurring-cases.csv) |

The Apple primary set flagged five 32×32 cases, a 1920×1080 C3 ROI copy,
a 640×480 horizontal concatenation and 320×240 findContours. Load varied
during measurement. The large swing in failure counts makes attribution
to a code change uncertain.

Three [additional Apple pairs](apple-m5/reverse-order/) used BA, AB, BA
and the same binaries. The failure counts were 10 / 55 / 168 for Core and
107 / 58 / 63 for Imgproc. [Across all six runs](apple-m5/reverse-order.csv),
no case failed six times. findContours and pyrUp failed five times each.
F32 C3 Exact Nearest at 0.75 scale failed once.

On Linux, splitting norm accumulation and using a fixed output width
in the C3-to-C4 affine transform did not transfer well. The 1920×1080
U8 C3 L2 case took 0.183873 ms against 0.125760 ms, a paired ratio of
1.464. The F32 transform ratio was 1.248. Restore the previous x86 paths
and remeasure. Five reshape rows, one skinny GEMM and a bitwise AND
accounted for the remaining seven recurring cases.

## Correctness and checksums

- The [upstream differential suite](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp)
  now reproduces the stable 640×480 F32 Linear inputs for C1, C3 and C4.
  Earlier cvh code rounded the scale to float before computing the
  coordinates. In the initial padded-input check, 24 of 32 cases exceeded
  the existing absolute error limit of 1e-5. The candidate computes the
  half-pixel location in double, converts the location to float and uses
  the weighted sum. All three benchmarks therefore have new checksums.
  These are the only differences from 554e825 on either host.
  The six two-plane YUV corrections, U8 Linear at C4 on Apple and C3
  on Linux, and two Linux skinny GEMM differences from 5aded64 remain
  as documented in the previous review.
- Gradient, top-hat and black-hat now honor the input and output row
  strides. A one-column regression test saw a padding byte change from
  173 to 62 before the fix. Sentinel and upstream tests now pass.
- The [first CI run](https://github.com/zihaomu/cvh/actions/runs/49276892747)
  detected a mismatch between Pipeline and direct F32 Resize on four of
  64 deterministic chains. The candidate shares coordinate and weight
  arithmetic for F32 image stages. The original error threshold, U8 input
  arithmetic and Exact division remain in force.

### Development diagnostics

These Apple trials used local edits over 86860c6 against the previous
554e825 binary. Both used AB, BA, AB and the internal settings above.
They are kept apart from the clean candidate results.

- The [first implementation](diagnostics/lookup/) had 35 recurring
  Normalize regressions. The 1920×1080 U8 C3 L1 median rose from
  2.002829 to 3.270890 ms. We rejected that version.
- A [second Core trial](diagnostics/binary/) located the 0/1 transition
  using the same U8 conversion and retained the original masked path.
  Its 716 checksums matched. The three rounds had 352, 173 and 453
  slowdowns, with six recurring Normalize cases. The machine was busy.
  These runs explain the choice of implementation and cannot establish
  release performance. Each diagnostic directory records its input hashes.

## OpenCV comparisons

Each full single-thread run covered 369 comparable rows and one BGR-to-NV12
encoder without a single-call equivalent. Ratios below are geometric means
of **OpenCV time divided by cvh time**, so a value above one favors cvh.
The runner takes the best of five repeats of ten iterations after two
warmups, with the existing GEMM work cap. Square 512 uses one warmup and
one timed iteration per repeat.

| Host | Auto | Forced UI | Forced scalar | Observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8645](../2026-12-14-p8-residual-apple-m5-opencv-upstream-performance.en.md) | [0.7534](apple-m5/ui.en.md) | [0.3284](apple-m5/scalar.en.md) | 47 NEON including ten GEMM, 322 unknown |
| Linux AMD EPYC 7763 | [0.7240](../2026-12-14-p8-residual-linux-x86-64-opencv-upstream-performance.en.md) | [0.7225](linux-x86-64/ui.en.md) | [0.2920](linux-x86-64/scalar.en.md) | Ten AVX2 GEMM, 359 unknown |

Neither forced run reported a direct NEON or AVX2 path. Unknown ISA can
include UI kernels. The CSV separates the algorithm, dispatch and observed
ISA and keeps the result probe. Full-output differential tests establish
correctness. Hostnames are withheld and CSV hashes reflect LF line endings.

## Pipeline and example costs

Each session covers PF1–PF6 with four implementations in hot and streaming
cache modes. The reference and candidate use equivalent interpolation,
layouts and the Exact contract. Settings are 20 warmups, 50 frames per
sample, 15 samples, one thread and a 64 MiB streaming ring. The predicate
gate combines stability, median speedup, confidence interval and the result
in the other cache mode.

| Host | Rows above 3% CV | Hot passes | Streaming passes | Aggregate |
| --- | ---: | --- | --- | --- |
| [Apple M5](apple-m5/pipeline.en.md) | 120/144 | None | None | [CSV](apple-m5/pipeline-aggregate.csv) |
| [Apple repeat](apple-m5/pipeline-repeat/pipeline.en.md) | 140/144 | None | None | [CSV](apple-m5/pipeline-repeat/pipeline-aggregate.csv) |
| [Linux](linux-x86-64/pipeline.en.md) | 2/144 | None | PF5 | [CSV](linux-x86-64/pipeline-aggregate.csv) |

The additional Apple measurements are diagnostic. All aggregate CSVs and
reports replayed byte for byte. To reproduce them, restore the three session
CSVs and metadata to the relative directory in each `output_csv` and use
[the aggregator](../../../../scripts/report_pipeline_proof.py) as in
[the runner](../../../../scripts/measure_candidate.sh).

[Apple example measurements](apple-m5/model-input-cost.csv) use three
builds of [model_input.cpp](../../../../examples/model_input.cpp) with
AppleClang 21, C++17, `-O3 -DNDEBUG` and only `CVH_ENABLE_OPTIMIZATION`
varied. Median compile and link time was 1.40 s on and 1.08 s off.
Executables were 188,360 and 170,952 bytes. Median peak RSS from
`/usr/bin/time -l` was 2,932,736 bytes in both modes. The caller provides
460,800 bytes of NV12 input and 602,112 bytes of F32 output. The plan has
a 16-byte handle, 4,704 bytes of tables and zero temporary workspace bytes.
