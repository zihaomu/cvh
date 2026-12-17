# P8 performance follow-up on Apple M5 and Linux x86-64

17 December 2026 · [Measured revision](https://github.com/zihaomu/cvh/commit/6117e2916ea59bb0c3d639b0d9d76be572a752e2) · [Platform CI](https://github.com/zihaomu/cvh/actions/runs/50036692371) · [Linux measurements](https://github.com/zihaomu/cvh/actions/runs/50036686664)

**The performance gate remains closed.** All six correctness jobs passed. M5 recorded
451 timing pairs over the limit and two invalid pairs. The EPYC 9V45 recorded 249
over the limit. No release or general speed claim follows from this run.

## Release comparison

Each host compared clean cvh revision `6117e29` with `5aded64` in Release mode.
Both programs used one thread, the stable inventory, two warmups, 20 calls per sample
and five samples. Each pair covers 716 Core and 204 Imgproc cases. The excluded
cubic resize case stays in the raw files. Three primary pairs triggered one
reverse-order supplement using the same four binaries. A denotes the baseline.

| Pair | Order | M5 Core | M5 Imgproc | EPYC Core | EPYC Imgproc |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | AB | 57 | 8 | 42 | 4 |
| 2 | BA | 87 | 2 | 26 | 8 |
| 3 | AB | 80 | 1 | 36 | 6 |
| 4 | BA | 57 | 11 | 19 | 2 |
| 5 | AB | 89 | 1 | 33 | 6 |
| 6 | BA | 52 | 6 | 58 | 9 |

The table counts `current_ms / baseline_ms - 1.0 > 0.08` for positive medians.
In M5 pairs 5 and 6, the 32×32 U8 default infinity norm and full clone each went
from 75 to 81 ns. The existing floating-point rule flags both. Exact decimal
comparison yields 449 M5 misses and 249 EPYC misses. On M5, 4,096-point
`isContourConvex` returned a zero candidate median in pairs 2 and 4.
The [long-batch control](g6b/convex/pairs.csv) produced six valid pairs.
It cannot replace the invalid release measurements.

| Host and all cases | Valid with no misses | 1–4 misses | 5–6 misses | Invalid case | Same-binary gaps over 8% |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Apple M5](g6-final/apple-m5/cases.csv) | 707 | 185 | 27 | 1 | 968/5,518 |
| [AMD EPYC 9V45](g6-final/linux-x86-64/cases.csv) | 776 | 135 | 9 | 0 | 402/5,520 |

For each binary, compare pairs 1/2, 3/4 and 5/6 using the larger time divided
by the smaller one. Among the recurrent cases, 17 on M5 and five on EPYC had a
median gap of at most 4% on each side. These counts help prioritize investigation.
Every miss still counts. [M5 CPU samples](g6-final/apple-m5/cpu.csv) showed
median idle time of 78% across 88 intervals, including compilation. The machine
was on AC power with no thermal warning at the start or finish.
The [hosted Linux job](g6-final/linux-x86-64/environment.txt) reported one
available CPU and no readable quota value.

## What changed

The following numbers are median paired cvh time ratios against `5aded64`.
Lower is faster. Parentheses show the number of misses in six pairs.
The [M5](g6-final/apple-m5/targets.csv) and [EPYC](g6-final/linux-x86-64/targets.csv)
tables retain the 47 original focus cases. All additional investigations use the
full case tables or separate diagnostics.

| Case | Apple M5 | EPYC 9V45 |
| --- | ---: | ---: |
| U8 1080p C1 all-zero findNonZero | 0.3131 (0) | 0.9343 (1) |
| U8 32×32 C1 convertScaleAbs | 0.5626 (0) | 0.7352 (0) |
| U8 1080p C3 reshape | 0.9565 (0) | 0.7303 (0) |
| F32 1080p C1 reshape | 0.9583 (0) | 0.7388 (0) |
| U8 1080p C3 reuse | 0.8885 (1) | 1.1500 (5) |
| U8 1080p C3 alternate shape | 1.3497 (5) | 0.9211 (0) |
| U8 1080p C3 release and create | 1.0564 (2) | 1.0282 (0) |
| U8 640×480 C3 mean, default | 1.2379 (5) | 1.0015 (0) |
| F32 1080p C1 patchNaNs | 0.7281 (0) | 0.9764 (1) |

The [direct comparison against the previous product](../../../../doc/cvh-p8-g6b.md)
separates these changes from earlier P8 work. ARM64 checks two U8 vectors at
a time in zero prefixes. [Dense input regressions](../../../../doc/cvh-p8-g3c.md)
led to withdrawing the x86 scan changes. Assigning views of the same allocation
and rank now avoids redundant reference count updates. Destination preparation
compares dimensions directly. U8 conversion clamps before rounding.
The original Xeon 8370C was unavailable for an exact repeat of its reshape result.

### Remaining risks

- **Linux F32 scanning.** Zero and sparse-tail inputs exceeded the limit in
  all six pairs for both sizes. The respective ratios were 1.4165 and 2.0589 at
  640×480, and 1.3049 and 1.7830 at 1080p. The 1080p sparse-tail case added
  a median 83.7 µs per call. On an [earlier EPYC 9V45](../2026-12-15-p8-rows/linux-x86-64/internal/)
  running `57a4df8`, all four also missed in all three pairs against `5aded64`.
  This predates the current ARM64 change. Compare sparse, zero and dense F32
  inputs on a fixed 9V45 before changing the scan loop. Both sides report
  `opencv_ui`. Actual ISA was not independently measured for these internal rows.
- **Other Linux cases.** Three same-shape reuse cases, B packing for 128-square
  GEMM and the S32 point bounding rectangle account for the other five repeats.
  The three reuse medians on the candidate were 12 ns. The point case also
  missed all three times on the earlier 9V45.
- **M5.** Of 27 recurrent misses, 26 were at 640×480. The other was alternating
  1080p C3 creation. Mean and standard deviation together added a median
  102.7 µs at 640×480 C3. Of the 27 cases, 22 also recurred in the previous
  M5 run. In [three full Core controls](../../../../doc/cvh-p8-g6g.md), the
  [21 recurring C3 cases](g6g/watch.csv) had 1, 5 and 0 misses out of 126
  for baseline self-comparison, common-source comparison and candidate
  self-comparison. None recurred five times. A single cause remains unproven.

### Previous candidates and measurement controls

| Measured cvh | Apple M5 misses / invalid | Linux CPU | Linux misses / invalid |
| --- | ---: | --- | ---: |
| [c221798](../../../../doc/cvh-p8-g6c.md) | [746 / 1](g6c/apple-m5/cases.csv) | EPYC 7763 | [280 / 0](g6c/linux-x86-64/cases.csv) |
| [7040e28](../../../../doc/cvh-p8-g6e1.md) | [479 / 2](g6/apple-m5/cases.csv) | Xeon 8573C | [200 / 0](g6/linux-x86-64/cases.csv) |
| [6117e29](../../../../doc/cvh-p8-g6f.md) | [451 / 2](g6-final/apple-m5/cases.csv) | EPYC 9V45 | [249 / 0](g6-final/linux-x86-64/cases.csv) |

The first two Linux runs had six misses each on 12 F32 column reductions
and on S32 point moments. The [same-source controls](../../../../doc/cvh-p8-g6e.md)
did not reproduce that pattern. The last build kept `7040e28` product headers
and isolated the diagnostic timer from default benchmark builds. On this
9V45, the 12 median reduction ratios ranged from 1.0052 to 1.0530 with five
misses in 72 pairs. Moments measured 1.0139 with zero misses. The hosted CPU
changed, so the effect of timer isolation alone remains unknown.

The [historical positive and negative controls](../../../../doc/cvh-p8-g2b.md)
detected the known row-square regression in six of six pairs and the fix in
zero of six. [Grouping](../../../../doc/cvh-p8-g2c.md) raised directional
misses in self-comparisons. Calibration and grouping remain diagnostic.
The [step log](../../../../doc/cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)
links every experiment, including discarded implementations.

## OpenCV and Pipeline

OpenCV time divided by cvh time is the **opposite ratio** to the internal
table. Values above one favor cvh. Each full single-thread run used two warmups,
ten iterations and five samples. The geometric means cover 369 supported cases.
The CSV retains the unsupported `BGR2NV12_u8` case.

| Host | Product Auto | Forced UI | Scalar | Observed ISA in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8755](../2026-12-17-p8-followup-apple-m5-opencv-upstream-performance.en.md) | [0.7660](g6-final/apple-m5/ui.en.md) | [0.3240](g6-final/apple-m5/scalar.en.md) | 47 NEON, 322 unknown |
| EPYC 9V45 | [0.6655](../2026-12-17-p8-followup-linux-x86-64-opencv-upstream-performance.en.md) | [0.6643](g6-final/linux-x86-64/ui.en.md) | [0.2747](g6-final/linux-x86-64/scalar.en.md) | 10 AVX2, 359 unknown |

UI and scalar reported unknown ISA for all 369 supported rows. The CSV
separates algorithm, dispatch and observation. Both platforms used OpenCV
`d48bf69f65444a13f8a34b8982b083c1b78fa0e8` and recorded a dirty reference tree.
The M5 difference is the existing build-directory ignore rule. On Linux the
tracked-source fingerprint matches the clean pinned index. The workflow builds
in an untracked `build-slim` subdirectory. Both cvh checkouts were clean.

Against `5aded64`, six two-plane color checksums and four resize checksums
changed on both machines, plus two GEMM checksums on Linux. Two partial F32
mask copies changed dispatch. The [previous product](../2026-12-15-p8-arm64/README.md)
and the final candidate match on all 920 checksums and dispatch labels on
each platform. The upstream differential jobs passed with optimization on and off.

Each host provided three Pipeline sessions. All 144 rows per host matched the
independent oracle, including 36 normalize-bitwise checks. Both hot and streaming
family gates failed on both hosts. No family or edge-device claim follows.

| Corrected report | Rows with CV over 3% | Passing individual comparisons | Aggregate |
| --- | ---: | --- | --- |
| [M5](g6-final/apple-m5/pipeline-corrected/pipeline.en.md) | 33/144 | PF1 streaming, PF4 hot, PF5 hot, PF6 streaming | [CSV](g6-final/apple-m5/pipeline-corrected/pipeline-aggregate.csv) · [Metadata](g6-final/apple-m5/pipeline-corrected/pipeline-aggregate.meta.json) |
| [EPYC](g6-final/linux-x86-64/pipeline-corrected/pipeline.en.md) | 63/144 | None | [CSV](g6-final/linux-x86-64/pipeline-corrected/pipeline-aggregate.csv) · [Metadata](g6-final/linux-x86-64/pipeline-corrected/pipeline-aggregate.meta.json) |

The original session reports contain a fixed conclusion about PF1–PF4 and PF6.
Use the corrected links above. [Reporter revision 5848edb](../../../../doc/cvh-p8-g6h.md)
replayed the same inputs in new directories. Every aggregate CSV is byte-identical
to the original. Only the Markdown digest changed in each aggregate metadata file.
Earlier archives retain their original reports.

## Recheck the release decision

Run from the repository root. Both commands return 1 for these completed,
blocked datasets. Exit 2 indicates an incomplete or inconsistent collection.

```bash
python3 -B benchmark/internal/evidence.py benchmark/opencv_compare/results/2026-12-17-p8-followup/g6-final/apple-m5 --require-pass
python3 -B benchmark/internal/evidence.py benchmark/opencv_compare/results/2026-12-17-p8-followup/g6-final/linux-x86-64 --require-pass
```

Raw internal CSV files and summaries live under each host's `internal/` directory.
For Pipeline replay, copy `pipeline-{1,2,3}.csv` and their `.meta.json` sidecars into
a fresh directory named by the original `output_csv` parent. Run
`scripts/report_pipeline_proof.py` from its parent with those three relative CSV
paths and the two recorded output names. Compare the resulting files with
`pipeline-corrected/`. No remeasurement is required.
