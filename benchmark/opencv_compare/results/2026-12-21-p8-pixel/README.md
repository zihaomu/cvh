# P8 pixel operations and PF6 on Apple M5 and AMD EPYC 9V45

2026-12-21 · [G35 review in Chinese](../../../../doc/cvh-p8-g35.md) · [Plan](../../../../doc/cvh-v0.1-p8-correctness-and-release-plan.md)

**Release remains blocked.** The six [correctness jobs](https://github.com/zihaomu/cvh/actions/runs/50789991595) passed on `a2e1c7f`. The [Linux run](https://github.com/zihaomu/cvh/actions/runs/50789986254) collected complete data. Both hosts have internal timing misses and unstable Pipeline sessions.

| Host | Product Auto | Raw data | Metadata | Pipeline | Internal |
| --- | --- | --- | --- | --- | --- |
| Apple M5 | [Report](../2026-12-21-p8-pixel-apple-m5-opencv-upstream-performance.en.md) | [CSV](../2026-12-21-p8-pixel-apple-m5-opencv-upstream-performance.csv) | [JSON](../2026-12-21-p8-pixel-apple-m5-opencv-upstream-performance.meta.json) | [Proof](apple-m5/pipeline.en.md) | [Six pairs](apple-m5/internal/) |
| Linux AMD EPYC 9V45 | [Report](../2026-12-21-p8-pixel-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](../2026-12-21-p8-pixel-linux-x86-64-opencv-upstream-performance.csv) | [JSON](../2026-12-21-p8-pixel-linux-x86-64-opencv-upstream-performance.meta.json) | [Proof](linux-x86-64/pipeline.en.md) | [Six pairs](linux-x86-64/internal/) |

| Host | Auto GM | Legacy misses | Exact misses / valid | Pipeline passes | CV misses | Hot GM | Streaming GM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M5 | 0.9099 | 905/5,520 | 905/5,518 | 0/12 | 98/144 | 3.613x | 3.452x |
| AMD EPYC 9V45 | 0.8344 | 196/5,520 | 195/5,520 | 1/12 | 30/144 | 2.399x | 1.548x |

Each host ran single-threaded Release builds. Auto GM is the geometric mean of OpenCV time divided by cvh time across 369 supported cases. The Auto, forced UI and forced scalar inventories each contain one unsupported conversion, BGR2NV12. The internal program compares 716 Core and 204 Imgproc cases in six pairs. Exact counts exclude nonpositive times. Legacy decisions are retained. Hot and streaming GM are Pipeline family speedups over OpenCV.

## What changed

On the same host, JET color mapping took 79.0% less time on M5 and 97.9% less on EPYC. Float-map remap at 1080p reduced time by 30.6% and 60.3%. The 640×480 grayscale bilateral filter reduced time by 41.2% and 28.3%, with a remaining gap to OpenCV on each host. The [G33 experiment](../../../../doc/cvh-p8-g33.md) rejected the alternate GEMM panels. The product keeps its original GEMM kernel.

The AVX2 PF6 path samples half-width nearest pixels from contiguous input, then writes normalized channels to separate planes. On EPYC its median latency fell from 0.381 to 0.090 ms hot and from 0.909 to 0.333 ms streaming. Two of three sessions met the stability requirement in each mode. All 36 fused Auto measurements per host passed bitwise checks with zero allocations per run. The [M5 standalone repeat](apple-m5/pipeline-isolated/pipeline.en.md) used the same executable and passed 3 of 12 predicates. The main measurement remains the release record.

## How to read and replay the data

- The baseline is `6d17148c962f3d1c482004fb77861d9433c8211f`. The candidate is `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`. The M5 baseline Auto executable matches the one built for `3e5687b`. Only reports and documentation changed before `6d17148`. See each host's `reference/operators.sha256` for executable identities.
- OpenCV was pinned to `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`. The M5 checkout had an existing change in `.gitignore`. Linux built inside its OpenCV checkout. Both dirty flags are retained. Compare hosts separately.
- The reference directories contain three full Auto comparisons in AB, BA, AB order, with two warmups, ten iterations and five repeats per invocation. Timing changes use the median of the three candidate-to-baseline time ratios. Baseline Pipeline CSVs use the same three-session recipe as each candidate. Aggregate metadata records the archived filenames, original collection commands and regenerated digests. Paths and line endings are normalized where necessary.
- [Image controls](controls/apple-m5/) use the same harness with header revisions `6d17148` and `18c57db`. The two GEMM CSVs in that directory record separate six-session sweeps in microseconds. The pack-only rows measure packing, with bitwise validation applied to compute variants. [Core controls](controls/apple-m5-core/) compare `6d17148` with `a2e1c7f` and repeat the candidate against itself. Calibrated batches are diagnostic only.
- [Two additional full runs](https://github.com/zihaomu/cvh/actions/runs/50795693034) used the same baseline and candidate on [Xeon 6973P-C](replicas/linux-1/) and [EPYC 9V45](replicas/linux-2/). Including the primary Linux run, 35 of 36 multichannel Gaussian pairs exceeded 1.08. The legacy 3x3 identifiers refer to 5x5 kernels. [Separate paired controls](https://github.com/zihaomu/cvh/actions/runs/50795764354) on [EPYC 9V45](controls/linux-1/) and [EPYC 7763](controls/linux-2/) show zero misses across 24 cross-version C3 and C4 Gaussian pairs. This archive includes the filter groups and self-comparisons from that workflow. The difference between measurement methods is unresolved.

Replay the official internal gate from the repository root. Exit code 1 with a complete collection indicates that timing checks failed. The second command reconstructs the Pipeline table in an ignored directory without changing the archive.

```sh
root=benchmark/opencv_compare/results/2026-12-21-p8-pixel
for host in apple-m5 linux-x86-64
do
  python3 -B benchmark/internal/evidence.py "$root/$host" --require-pass
  out="build-p8-pixel-replay/$host"
  mkdir -p "$out"
  python3 -B scripts/report_pipeline_proof.py \
    "$root/$host/pipeline-1.csv" "$root/$host/pipeline-2.csv" "$root/$host/pipeline-3.csv" \
    --output-csv "$out/pipeline-aggregate.csv" --output-md "$out/pipeline.en.md"
  cmp "$root/$host/pipeline-aggregate.csv" "$out/pipeline-aggregate.csv"
done
```
