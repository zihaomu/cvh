# P8 transpose, normal sampling, Sobel and perspective interpolation

2026-12-22 · [G47 review in Chinese](../../../../doc/cvh-p8-g47.md) · [Plan](../../../../doc/cvh-v0.1-p8-correctness-and-release-plan.md)

**Release remains blocked.** The [Linux run](https://github.com/zihaomu/cvh/actions/runs/50963691404) and the M5 run completed on `c0e16e0`. Both hosts missed the internal timing and Pipeline stability requirements. All six [correctness jobs](https://github.com/zihaomu/cvh/actions/runs/50966163638) passed on `10d7de2`, which only updates the expected test counts and documentation.

| Host | Product Auto | Raw data | Metadata | Pipeline | Internal |
| --- | --- | --- | --- | --- | --- |
| Apple M5 | [Report](../2026-12-22-p8-simd-apple-m5-opencv-upstream-performance.en.md) | [CSV](../2026-12-22-p8-simd-apple-m5-opencv-upstream-performance.csv) | [JSON](../2026-12-22-p8-simd-apple-m5-opencv-upstream-performance.meta.json) | [Proof](apple-m5/pipeline.en.md) | [Six pairs](apple-m5/internal/) |
| Linux AMD EPYC 9V45 | [Report](../2026-12-22-p8-simd-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](../2026-12-22-p8-simd-linux-x86-64-opencv-upstream-performance.csv) | [JSON](../2026-12-22-p8-simd-linux-x86-64-opencv-upstream-performance.meta.json) | [Proof](linux-x86-64/pipeline.en.md) | [Six pairs](linux-x86-64/internal/) |

| Host | Auto GM | Legacy misses | Exact misses / valid | Pipeline passes | CV misses | Hot GM | Streaming GM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M5 | 1.0108 | 545/5,520 | 544/5,518 | 2/12 | 65/144 | 3.605x | 3.463x |
| AMD EPYC 9V45 | 0.9019 | 145/5,520 | 145/5,520 | 4/12 | 10/144 | 2.400x | 1.593x |

Auto GM is the geometric mean of OpenCV time divided by cvh time across 369 supported single-threaded Release cases. BGR2NV12 remains unsupported. Each host ran Auto plus the forced scalar and UI inventories. Internal tests compare 716 Core and 204 Imgproc cases in six pairs. The exact counts exclude nonpositive times. Hot and streaming geometric means compare fused Auto with OpenCV.

## Results

- The baseline is `1a48656edd0d9dd809c849fcbfb4aa93819dfa45`. The candidate is `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`. In each reference directory, three paired Auto runs follow AB, BA, AB order. Each uses two warmups, ten iterations and five repeats subject to the existing case-specific limits. Percentages use the median of the three candidate-to-baseline time ratios. The overall geometric mean of baseline time divided by candidate time was 1.048× on M5 and 1.047× on EPYC, taking the median across pairs.
- On M5, NEON reduced 1080p C3 transpose time by 78.3% for U8 and 19.5% for F32. The F32 case still took 1.861 ms against OpenCV's 1.569 ms. NEON interpolation reduced U8 C3 perspective warp time by 37.2% while retaining scalar coordinates.
- On EPYC 9V45, the 1080p U8 C1 to F32 Sobel benchmark used AVX2 and took 0.196 ms against 2.356 ms in the baseline. Three-channel normal sampling took 25.0% less time for U8 and 26.4% less for F32. The [earlier two-runner check](https://github.com/zihaomu/cvh/actions/runs/50963341774) at `4d92e77` also showed gains in every pair on [Xeon 6975P-C](x86-core-imgproc/linux-1/) and [EPYC 7763](x86-core-imgproc/linux-2/). Sparse connected components exceeded the internal 8% limit in six of six pairs on Xeon and EPYC 9V45, and zero of six on EPYC 7763.
- The [independent GEMM repeat](https://github.com/zihaomu/cvh/actions/runs/50962739548) on Xeon compared `e2cea97` with `1a48656`, equivalent to the G40 product comparison. The [paired data](gemm-repeat/reference/) give a median time ratio of 0.997 for prepacked 512×512 FP32 matrices. The EPYC main run gave 0.996 with the newer baseline. One pair in each run still exceeded 1.08. See [G41](../../../../doc/cvh-p8-g41.md) for each ratio.
- Each Pipeline run used three sessions, 20 warmup frames and 15 samples of 50 frames per case. Stability depends on elapsed time for fused Auto and OpenCV. All four implementations contribute to the CV totals. The [independent M5 repeat](apple-m5/pipeline-isolated/pipeline.en.md) passed 1/12 with the same executable digest as the main run. Of 120 unstable rows across both M5 runs, none exceeded 3% CV in instructions per frame. Cycles per instruction exceeded 3% in 44 rows and cycles per CPU nanosecond in 63. These measurements include helper threads.
- [PF6 controls](controls/apple-m5/rings/) rotate the input ring target through 8, 64 and 128 MiB across three sessions. Each run kept the stable settings and used `--case PF6 --cache-mode both`. Streaming time for fused Auto rose from 0.113 ms at four frames to 0.130 ms at 25 frames and 0.133 ms at 49 frames. The smaller ring did not produce three stable sessions. The formal target remains 64 MiB.

## Reproduction

OpenCV was fixed at `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`. The M5 checkout had an existing change to `.gitignore`. Linux built inside the reference checkout. Both dirty flags are preserved. The M5 baseline executable was built at `fd29f29`, with only evidence and documentation changes before `1a48656`. See `reference/operators.sha256`. The independent M5 Pipeline repeat used `10d7de2`. Paths and line endings are normalized in the archive. Session metadata retains the collection command, and aggregate digests refer to the archived files.

Run the following from the repository root. A complete internal collection with timing misses returns 1. The Pipeline command regenerates each aggregate in an ignored directory and compares it with the archive.

```sh
root=benchmark/opencv_compare/results/2026-12-22-p8-simd
for host in apple-m5 linux-x86-64 gemm-repeat x86-core-imgproc/linux-1 x86-core-imgproc/linux-2
do
  python3 -B benchmark/internal/evidence.py "$root/$host" --require-pass || test "$?" = 1
done
for host in apple-m5 apple-m5/pipeline-isolated linux-x86-64 gemm-repeat
do
  out="build-p8-simd-replay/$host"
  mkdir -p "$out"
  python3 -B scripts/report_pipeline_proof.py \
    "$root/$host/pipeline-1.csv" "$root/$host/pipeline-2.csv" "$root/$host/pipeline-3.csv" \
    --output-csv "$out/pipeline-aggregate.csv" --output-md "$out/pipeline.en.md"
  cmp "$root/$host/pipeline-aggregate.csv" "$out/pipeline-aggregate.csv"
done
```
