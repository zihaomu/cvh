# P8 matrix and image operations on Apple M5 and AMD EPYC 9V45

2026-12-22 · [G40 review in Chinese](../../../../doc/cvh-p8-g40.md) · [Plan](../../../../doc/cvh-v0.1-p8-correctness-and-release-plan.md)

**Release remains blocked.** All six [correctness jobs](https://github.com/zihaomu/cvh/actions/runs/50953161957) passed on `fd29f29`. The [Linux workflow](https://github.com/zihaomu/cvh/actions/runs/50953156901) collected complete results. Both hosts have internal timing misses and unstable Pipeline measurements.

| Host | Product Auto | Raw data | Metadata | Pipeline | Internal |
| --- | --- | --- | --- | --- | --- |
| Apple M5 | [Report](../2026-12-22-p8-layout-apple-m5-opencv-upstream-performance.en.md) | [CSV](../2026-12-22-p8-layout-apple-m5-opencv-upstream-performance.csv) | [JSON](../2026-12-22-p8-layout-apple-m5-opencv-upstream-performance.meta.json) | [Proof](apple-m5/pipeline.en.md) | [Six pairs](apple-m5/internal/) |
| Linux AMD EPYC 9V45 | [Report](../2026-12-22-p8-layout-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](../2026-12-22-p8-layout-linux-x86-64-opencv-upstream-performance.csv) | [JSON](../2026-12-22-p8-layout-linux-x86-64-opencv-upstream-performance.meta.json) | [Proof](linux-x86-64/pipeline.en.md) | [Six pairs](linux-x86-64/internal/) |

| Host | Auto GM | Legacy misses | Exact misses / valid | Pipeline passes | CV misses | Hot GM | Streaming GM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M5 | 0.9839 | 726/5,520 | 726/5,519 | 4/12 | 32/144 | 3.612x | 3.483x |
| AMD EPYC 9V45 | 0.8676 | 257/5,520 | 257/5,520 | 2/12 | 39/144 | 2.389x | 1.585x |

Auto GM is the geometric mean of OpenCV time divided by cvh time across 369 supported single-threaded Release cases. Each host also ran the full scalar and UI inventories. BGR2NV12 remains unsupported. Internal comparisons use 716 Core and 204 Imgproc cases over six pairs. Exact counts exclude nonpositive times. The two Pipeline GM columns compare fused Auto with OpenCV.

## Findings

- In the full Linux internal benchmark, all 12 multichannel Gaussian pairs passed the 8% limit. The [Gaussian-only comparison](https://github.com/zihaomu/cvh/actions/runs/50952233816) from `e2cea97` to `3c6b67a` passed all 24 pairs on [EPYC 9V74](gaussian-only/linux-1/) and [Xeon Platinum 8573C](gaussian-only/linux-2/). A [separate comparison](https://github.com/zihaomu/cvh/actions/runs/50956149573) against the earlier `6d17148` also passed 24 of 24 on [Xeon 6975P-C](historical/linux-1/) and [Xeon Platinum 8573C](historical/linux-2/). The legacy C3 and C4 identifiers refer to 5×5 kernels. In the OpenCV comparison executable, these two operations took 3.8% and 3.4% longer than in the direct baseline.
- The EPYC 9V45 used AVX2 for three-channel transposition. On 1080p images, U8 took 74.3% less time and F32 took 63.9% less. Apple M5 used the existing scalar route.
- On M5 the SME path reduced 512×512 FP32 GEMM time by 92.4% end to end and 93.1% with a prepacked B matrix. The [screening data](controls/apple-m5/gemm/) include two six-session kernel comparisons in microseconds and three paired public API comparisons in milliseconds. Linux used AVX2. Its prepacked 512 case was 18.1% slower by median paired ratio and needs an independent repeat.
- The elapsed-time rule for each Pipeline session considers fused Auto and OpenCV. All four implementations contribute to the CV counts. Thread CPU samples are diagnostic. The [M5 repeat](apple-m5/pipeline-isolated/pipeline.en.md) used the same binary and passed zero of twelve predicates. Across both primary runs and the M5 repeat, 156 of 160 unstable rows also had high thread CPU variation. [PF6 scheduling controls](controls/apple-m5/pf6/) compare inherited QoS 33 with explicit user-initiated QoS 25 using the same diagnostic executable. The production scheduling policy is unchanged.

## Reproduction

- The primary baseline is `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4`. The candidate is `fd29f29a7b5e712da41b11998f8526cabfcc46c6`. The M5 baseline Auto executable was built for `a2e1c7f`. Only reports and documentation changed before `e2cea97`. See each host's `reference/operators.sha256`.
- OpenCV was pinned to `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`. The M5 checkout had an existing change to `.gitignore`. Linux built in the OpenCV checkout. Both dirty flags are retained.
- The reference directories contain three full Auto comparisons in AB, BA, AB order with two warmups, ten iterations and five repeats, subject to existing per-case limits. Changes use the median of the three same-host candidate-to-baseline ratios. Pipeline uses three sessions per revision and 15 samples of 50 frames per case after 20 warmups. Aggregate metadata includes archived filenames and regenerated digests. Individual session metadata retains the original collection commands. Paths and line endings are normalized where necessary.

Replay the official internal gate from the repository root. Exit code 1 with a complete collection indicates that timing checks failed. The second command reconstructs the Pipeline table in an ignored directory without changing the archive.

```sh
root=benchmark/opencv_compare/results/2026-12-22-p8-layout
for host in apple-m5 linux-x86-64
do
  python3 -B benchmark/internal/evidence.py "$root/$host" --require-pass
  out="build-p8-layout-replay/$host"
  mkdir -p "$out"
  python3 -B scripts/report_pipeline_proof.py \
    "$root/$host/pipeline-1.csv" "$root/$host/pipeline-2.csv" "$root/$host/pipeline-3.csv" \
    --output-csv "$out/pipeline-aggregate.csv" --output-md "$out/pipeline.en.md"
  cmp "$root/$host/pipeline-aggregate.csv" "$out/pipeline-aggregate.csv"
done
```
