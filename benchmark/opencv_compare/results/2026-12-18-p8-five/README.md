# P8 operator and Pipeline measurements

18 December 2026 · [Measured revision](https://github.com/zihaomu/cvh/commit/8b100a290d6f50a32e35d359cf3a8464d433e813) · [Correctness CI](https://github.com/zihaomu/cvh/actions/runs/50236448006) · [Linux pair](https://github.com/zihaomu/cvh/actions/runs/50236441037) · [Historical checks](https://github.com/zihaomu/cvh/actions/runs/50236608847)

**Release remains blocked.** All six correctness jobs passed. The five targeted changes are retained. Both current hosts exceeded the 8% internal limit in individual rounds and missed the Pipeline family gates.

## Scope and comparison

The current pair uses 075df85 as the baseline and 8b100a2 as the candidate. Each host ran both builds with one thread in Release against the same d48bf69 OpenCV reference. Separate full Auto, forced UI and scalar runs each yielded 369 supported rows. BGR2NV12 remains unsupported. The Auto geometric mean of OpenCV time divided by cvh time is 0.8951 on Apple M5 and 0.8035 on Intel Xeon 6973P-C.

| Host | Product report | Raw measurements | Build metadata | Pipeline | Paired Auto | Internal |
| --- | --- | --- | --- | --- | --- | --- |
| Apple M5 | [Auto](../2026-12-18-p8-five-apple-m5-opencv-upstream-performance.en.md) | [CSV](../2026-12-18-p8-five-apple-m5-opencv-upstream-performance.csv) | [JSON](../2026-12-18-p8-five-apple-m5-opencv-upstream-performance.meta.json) | [Stable](apple-m5/pipeline.en.md) | [Three pairs](apple-m5/reference/) | [Six pairs](apple-m5/internal/) |
| Xeon 6973P-C | [Auto](../2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](../2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.csv) | [JSON](../2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.meta.json) | [Stable](linux-x86-64/pipeline.en.md) | [Three pairs](linux-x86-64/reference/) | [Six pairs](linux-x86-64/internal/) |

The paired Auto sessions used AB, BA, AB order, two warmups, ten iterations and five repeats. The table shows the median time of each revision in milliseconds and the median of the three candidate/baseline ratios. All six result probes matched for every row on each host.

| Case | Host | Baseline ms | Candidate ms | Median ratio |
| --- | --- | ---: | ---: | ---: |
| 1080p U8 C3 divide | M5 | 2.4498 | 0.9802 | 0.4205 |
| 1080p U8 C3 divide | Xeon | 54.2656 | 1.2180 | 0.0222 |
| 1080p U8 C3 warpPerspective | M5 | 15.4344 | 12.1396 | 0.8004 |
| 1080p U8 C3 warpPerspective | Xeon | 36.4999 | 28.0975 | 0.7762 |
| 640×480 YUV444 to BGR | Xeon | 5.6186 | 0.5854 | 0.1042 |
| 640×480 I420 to BGR | Xeon | 5.7119 | 0.5898 | 0.1004 |
| 640×480 NV12 to BGR | Xeon | 3.3285 | 0.5774 | 0.1709 |

Divide and x86 YUV decoding used OpenCV universal intrinsics. Their observed ISA remains unknown in the raw data. The projective sampler was scalar. The M5 YUV path retained NEON. Separate-plane NV12 and YUV encoding are outside this change.

## Internal checks

Each host ran 716 Core and 204 Imgproc comparisons six times, alternating order. The M5 had 540 over-limit pairs out of 5,520 and the Xeon had 174. No case exceeded the limit in every round on either host. Checksums remained unchanged relative to 075df85. Five U8 divide rows switched from scalar to UI. Both complete collections fail the strict gate.

The two historical controls compare 8b100a2 with 5aded64 on the same runner within each control. In each cell below, the first ratio covers all-zero F32 input and the second covers sparse-tail input. Values below 1 mean shorter execution times.

| CPU | Baseline | 640×480 | 1920×1080 |
| --- | --- | --- | --- |
| [EPYC 9V45](epyc-9v45/internal/) | 5aded64 | 0.7314 / 0.7313 | 0.7391 / 0.7530 |
| [EPYC 7763](epyc-7763/internal/) | 5aded64 | 0.6859 / 0.5972 | 0.6291 / 0.6331 |
| [Xeon 6973P-C](linux-x86-64/internal/) | 075df85 | 0.4925 / 0.5444 | 1.0003 / 1.0016 |

All 48 historical F32 empty and sparse pairs stayed inside the limit. The two historical controls still report earlier checksum changes in two GEMM, six two-plane color and four resize cases. They also fail the complete gate.

## Fused preprocessing

The Xeon ran the AVX2 kernel in all 36 fused Auto rows. Cross-revision Pipeline checksums matched. The candidate passed nine of twelve individual predicates. PF2 streaming, PF3 streaming and PF6 hot failed the variation limit. The family speedups versus OpenCV were 2.417× hot and 2.381× streaming. Both family gates failed. The M5 passed zero individual predicates and both family gates failed. CPU results do not establish edge-device performance.

The M5 and Xeon directories include forced-mode reports, raw Pipeline sessions, paired CSVs, environment data and executable digests. Hostnames and local paths in metadata are normalized. Pipeline companion metadata points to the archived CSVs. Each session retains the original command in `collection_command`. Only the output argument changes in the replay command. Both upstream dirty flags are retained. The sibling checkout had an existing ignore-file change. The Linux reference was built inside the checkout. The six upstream mode CSVs use LF line endings. Timing fields and the original gate rules were preserved.

To replay the internal summaries from the repository root, run the following command for each platform directory. Add `--require-pass` to enforce the release decision.

```sh
python3 -B benchmark/internal/evidence.py benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64
```

See the [engineering review](../../../../doc/cvh-p8-g17.md) for the per-case Pipeline comparison and residual issues.
