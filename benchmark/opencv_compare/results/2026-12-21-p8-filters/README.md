# P8 filters, image input and Pipeline measurements

21 December 2026 · [Chinese review](../../../../doc/cvh-p8-g29.md) · [Execution plan](../../../../doc/cvh-v0.1-p8-correctness-and-release-plan.md)

**Release remains blocked.** The [correctness run](https://github.com/zihaomu/cvh/actions/runs/50754686053) for `3e5687b` passed. Both hosts still have timing misses. No release, tag or merge was made.

## Final reports

| Host | Product Auto | Data | Metadata | Pipeline | Internal |
| --- | --- | --- | --- | --- | --- |
| Apple M5 | [Report](../2026-12-21-p8-filters-apple-m5-opencv-upstream-performance.en.md) | [CSV](../2026-12-21-p8-filters-apple-m5-opencv-upstream-performance.csv) | [JSON](../2026-12-21-p8-filters-apple-m5-opencv-upstream-performance.meta.json) | [Proof](apple-m5/pipeline.en.md) | [Six pairs](apple-m5/internal/) |
| Intel Xeon Platinum 8573C | [Report](../2026-12-21-p8-filters-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](../2026-12-21-p8-filters-linux-x86-64-opencv-upstream-performance.csv) | [JSON](../2026-12-21-p8-filters-linux-x86-64-opencv-upstream-performance.meta.json) | [Proof](linux-x86-64/pipeline.en.md) | [Six pairs](linux-x86-64/internal/) |

Each build used Release mode with one thread. Auto, forced UI and forced scalar each passed all 369 supported cases per host. BGR2NV12 remains unsupported. Auto GM is the geometric mean of OpenCV time divided by cvh time. A value above one favors cvh. Core and Imgproc contain 716 and 204 comparable cases per session. Legacy misses retain the original decision. Exact counts exclude nonpositive timings. Pipeline has twelve case and cache combinations and 144 implementation measurements. The last two columns report family geometric means against OpenCV. Speed alone cannot pass the stability checks.

| Build and CPU | Auto GM | Legacy misses | Exact misses / valid | Pipeline passes | CV above 3% | Hot GM | Streaming GM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3e6ab23 · Apple M5 | 0.9119 | 479/5,520 | 479/5,517 | 4/12 | 48/144 | 3.644x | 3.509x |
| 3e6ab23 · AMD EPYC 9V74 | 0.8237 | 189/5,520 | 189/5,520 | 4/12 | 7/144 | 1.480x | 1.271x |
| dd9233a · Apple M5 | 0.9145 | 928/5,520 | 926/5,519 | 4/12 | 48/144 | 3.670x | 3.534x |
| dd9233a · Intel Xeon 6975P-C | 0.8715 | 142/5,520 | 142/5,520 | 7/12 | 13/144 | 2.926x | 2.819x |
| 3e5687b · Apple M5 | 0.9130 | 751/5,520 | 751/5,519 | 2/12 | 67/144 | 3.739x | 3.619x |
| 3e5687b · Intel Xeon Platinum 8573C | 0.8783 | 108/5,520 | 108/5,520 | 10/12 | 6/144 | 2.944x | 2.712x |

## Three paired runs against 256c6f0

The table gives the median time per build and the median of the three paired percentage changes. OpenCV times are from the same three candidate runs. Negative changes indicate lower elapsed time. Each pair used the same host. The order was AB, BA, AB with 2 warmups, 10 iterations and 5 repeats. See [M5 runs](apple-m5/reference/) and [Linux runs](linux-x86-64/reference/). The reference folders also include three Pipeline sessions built from the baseline. The baseline and candidate are compared only within a host and measurement set.

| Operation in ms | M5 before → after | Change | OpenCV | Linux before → after | Change | OpenCV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p Canny L1 | 27.851 → 5.847 | -79.0% | 29.691 | 55.128 → 5.207 | -90.6% | 40.455 |
| 320×240 CCORR 16×16 | 1.376 → 1.372 | -0.1% | 0.804 | 15.071 → 1.707 | -88.7% | 1.979 |
| 1080p projective U8 C3 | 7.545 → 8.183 | +6.3% | 7.387 | 24.079 → 13.373 | -44.5% | 14.070 |
| 640×480 YUY2 to BGR | 0.106 → 0.106 | ≈ 0% | 0.072 | 4.087 → 0.200 | -95.1% | 0.117 |
| 640×480 two-plane NV12 to BGR | 0.090 → 0.090 | ≈ 0% | 0.073 | 0.168 → 0.113 | -32.6% | 0.105 |
| 640×480 bilateral U8 C1 | 1.876 → 1.918 | +2.4% | 0.965 | 5.040 → 5.050 | +0.3% | 0.853 |

The observed ISA for Canny remains unknown even though the dispatch label is `opencv_ui`. Linux reported AVX2 on U8 template matching, projective warp and packed YUY2. The M5 uses NEON for YUY2. PF3 used NEON on M5 and AVX2 on Linux. Pipeline used 20 warmups and 15 samples of 50 iterations, with hot and 64 MiB streaming modes in each of three sessions. Outputs matched the scalar oracle bit for bit and every fused Auto row reported zero allocations.

## Internal filter checks

Each cell gives the median candidate to baseline time ratio at 640×480 and the count over 1.08. Historical `3x3_*` Gaussian keys for C3 and C4 identify a 5×5 kernel. Squared box uses 3×3 U8 C1 input and F64 output.

| Builds and CPU | Gaussian C1 | Gaussian C3 | Gaussian C4 | Squared box F64 |
| --- | ---: | ---: | ---: | ---: |
| 12a6998 → 256c6f0 · Intel Xeon Platinum 8370C | 1.0710 (0/6) | 1.0920 (6/6) | 1.0770 (2/6) | 1.0687 (2/6) |
| 12a6998 → 256c6f0 · AMD EPYC 9V74 | 1.0908 (5/6) | 1.0940 (6/6) | 1.0910 (6/6) | 1.1164 (6/6) |
| 256c6f0 → 3e6ab23 · Apple M5 | 1.0410 (1/6) | 1.0360 (1/6) | 1.0377 (0/6) | 0.9739 (1/6) |
| 256c6f0 → 3e6ab23 · AMD EPYC 9V74 | 1.0018 (0/6) | 1.0012 (0/6) | 1.0013 (0/6) | 0.9064 (0/6) |
| 256c6f0 → dd9233a · Apple M5 | 1.0666 (1/6) | 1.0204 (0/6) | 1.0204 (0/6) | 0.2197 (0/6) |
| 256c6f0 → dd9233a · Intel Xeon 6975P-C | 0.5613 (0/6) | 0.4382 (0/6) | 0.4305 (0/6) | 0.1968 (0/6) |
| 3e6ab23 → dd9233a · Intel Xeon 6975P-C | 0.5599 (0/6) | 0.4381 (0/6) | 0.4272 (0/6) | 0.2008 (0/6) |
| 3e6ab23 → dd9233a · AMD EPYC 9V74 | 0.5658 (0/6) | 0.4628 (0/6) | 0.4516 (0/6) | 0.1018 (0/6) |
| 256c6f0 → 3e5687b · Apple M5 | 0.9942 (0/6) | 1.0312 (2/6) | 1.0243 (1/6) | 0.2077 (0/6) |
| 256c6f0 → 3e5687b · Intel Xeon Platinum 8573C | 0.5847 (0/6) | 0.4734 (0/6) | 0.4694 (0/6) | 0.1743 (0/6) |

[Historical reruns](historical/) reproduced the previous regressions on EPYC 9V74. [Filtering in isolation](filter-only/) yielded no misses in the 48 target pairs. The full suites still had other timing misses.

## Two-plane YUV

The first and second builds regressed on two-plane 4:2:0 in the internal executable. The standalone Auto executable did not reproduce the same slowdown. The last build groups the four luma positions of a chroma cell and packs two output rows together. Each range covers three median ratios at 640×480, 1280×720 and 1920×1080. Each count covers all six pairs per size.

| Builds and CPU | NV12 range of medians | Above limit | NV21 range of medians | Above limit |
| --- | ---: | ---: | ---: | ---: |
| 256c6f0 → 3e6ab23 · AMD EPYC 9V74 | 1.1958–1.2043 | 18/18 | 1.1849–1.1938 | 18/18 |
| 256c6f0 → dd9233a · Intel Xeon 6975P-C | 1.1896–1.1994 | 18/18 | 1.1751–1.1839 | 18/18 |
| dd9233a → 3e5687b · Intel Xeon 6975P-C | 0.5591–0.5624 | 0/18 | 0.5679–0.5717 | 0/18 |
| dd9233a → 3e5687b · AMD EPYC 9V74 | 0.5252–0.5499 | 0/18 | 0.5301–0.5524 | 0/18 |
| 256c6f0 → 3e5687b · Intel Xeon Platinum 8573C | 0.6656–0.6739 | 0/18 | 0.6640–0.6730 | 0/18 |

The [direct comparison](yuv-only/) against dd9233a reduced median decoding times by 43–47% across the two hosts, with no checksum changes. The source changes also include the [parent ROI test correction](../../../../doc/cvh-p8-g29a.md).

## Provenance and controls

- [First build](initial/) includes operator and Pipeline measurements for 3e6ab23. [Filtered build](filtered/) contains dd9233a. The latter's Linux tests reported an incorrect expectation about the width of a non-isolated ROI. Its performance data is retained for diagnosis. The final product revision is 3e5687b.
- [Initial controls](controls/apple-m5/) include paired measurements and three M5 PF3 diagnostics. Sampling into U8 and normalizing into F32 were timed separately. The extra intermediate stores prevent adding these times to predict fused throughput.
- [Filtered controls](controls/apple-m5-filtered/) include a self-comparison, a partially overlapping comparison and an independent rerun. The [overlapping Pipeline run](filtered/apple-m5/pipeline-overlap/pipeline.en.md) started during paired calibration. The [standalone run](filtered/apple-m5/pipeline-standalone/pipeline.en.md) started after all other benchmarks finished. Neither replaces the formal result.
- [Layout control](controls/apple-m5-layout/) uses the same M5 Imgproc object file for both links. The default link and a link with `-Wl,-order_file,order.txt` ran in alternating order for six pairs. The bilateral loop had identical instruction bytes. Relinking cut median time by 17–19% across three sizes. No custom link order was applied to product targets.
- [Final controls](controls/apple-m5-final/) contain the focused lists, batches, compiler identities and binary hashes for recurring M5 cases. Every calibration is separate from the release checks.
- Linux collections are [historical](https://github.com/zihaomu/cvh/actions/runs/50743087831), [initial](https://github.com/zihaomu/cvh/actions/runs/50743877023), [filtered](https://github.com/zihaomu/cvh/actions/runs/50748217904), [filter comparison](https://github.com/zihaomu/cvh/actions/runs/50748789202), [two-plane comparison](https://github.com/zihaomu/cvh/actions/runs/50754291281) and [final](https://github.com/zihaomu/cvh/actions/runs/50754231065).
- OpenCV was pinned at `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`. The M5 checkout had a pre-existing .gitignore change and the Linux runner built under the reference checkout. Dirty flags were preserved. Host paths were normalized. Auto, forced UI and scalar tables use LF endings. Pipeline sidecars retain the collection command and use the archived paths for replay.

## Replay

From the repository root, use [measure_candidate.sh](../../../../scripts/measure_candidate.sh) at the candidate revision with a clean checkout, a pinned OpenCV build under `build-slim`, and a new output path. [The on-demand workflow](../../../../.github/workflows/ci-compare-on-demand.yml) contains the Linux collection and pairing commands. Use the following commands to check either archived host. The internal checker returns 1 for these complete but failing runs. The aggregate command writes to a separate directory.

```bash
d=benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5
python3 benchmark/internal/evidence.py "$d" --require-pass
out=$(mktemp -d)
python3 scripts/report_pipeline_proof.py "$d"/pipeline-1.csv "$d"/pipeline-2.csv "$d"/pipeline-3.csv \
    --output-csv "$out/aggregate.csv" --output-md "$out/report.md"
cmp "$d/pipeline-aggregate.csv" "$out/aggregate.csv"
```
