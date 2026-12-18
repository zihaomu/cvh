# P8 geometry, YUV decoding and fused preprocessing

18 December 2026 · [Measured revision](https://github.com/zihaomu/cvh/commit/aca6f6624a9b8d27f58e367f6657359702945b96) · [Correctness](https://github.com/zihaomu/cvh/actions/runs/50252147943) · [Linux measurements](https://github.com/zihaomu/cvh/actions/runs/50252143275) · [Linux controls](https://github.com/zihaomu/cvh/actions/runs/50252152549) · [Filter checks](https://github.com/zihaomu/cvh/actions/runs/50259747587) · [Engineering review](../../../../doc/cvh-p8-g22.md)

**Correctness passed. Release remains blocked.** Both full collections exceeded the 8% internal timing limit. Neither host passed the Pipeline family requirements for either cache mode.

## Reports

| Host | Auto | Raw data | Configuration | Pipeline |
| --- | --- | --- | --- | --- |
| Apple M5 | [Report](../2026-12-18-p8-video-apple-m5-opencv-upstream-performance.en.md) | [CSV](../2026-12-18-p8-video-apple-m5-opencv-upstream-performance.csv) | [Metadata](../2026-12-18-p8-video-apple-m5-opencv-upstream-performance.meta.json) | [Primary](apple-m5/pipeline.en.md) · [Isolated repeat](apple-m5/pipeline-isolated/pipeline.en.md) |
| Linux AMD EPYC 9V74 | [Report](../2026-12-18-p8-video-linux-x86-64-opencv-upstream-performance.en.md) | [CSV](../2026-12-18-p8-video-linux-x86-64-opencv-upstream-performance.csv) | [Metadata](../2026-12-18-p8-video-linux-x86-64-opencv-upstream-performance.meta.json) | [Primary](linux-x86-64/pipeline.en.md) |

Both hosts used one thread in Release against OpenCV d48bf69. Auto, forced UI and scalar each passed 369 supported cases. BGR2NV12 remains unsupported. In the standalone Auto reports the geometric mean of OpenCV time divided by cvh time was 0.8941 on M5 and 0.7694 on EPYC. The paired measurements below use separate runs.

## Same-host comparisons

Each host compared 12a6998 with aca6f66. The operator programs alternated AB, BA, AB with two warmups, ten iterations and five repeats. All six result probes matched per case. Each time column is a median in milliseconds. The ratio column is the median of candidate time divided by baseline time within each pair. Lower ratios are better.

| Workload | Host | Baseline ms | Candidate ms | Ratio |
| --- | --- | ---: | ---: | ---: |
| 1080p U8 C3 warpPerspective | M5 | 13.78670 | 7.57964 | 0.5498 |
| 1080p U8 C3 warpPerspective | EPYC | 41.19645 | 22.84348 | 0.5545 |
| 640×480 two-plane NV12 to BGR | M5 | 0.35001 | 0.08979 | 0.2565 |
| 640×480 two-plane NV12 to BGR | EPYC | 0.29164 | 0.12180 | 0.4165 |
| 640×480 packed NV12 to BGR | EPYC | 0.53975 | 0.12141 | 0.2248 |
| 640×480 I420 to BGR | EPYC | 0.54066 | 0.12451 | 0.2299 |

The new C3 projective path reported scalar on M5 and OpenCV universal intrinsics on EPYC. Its ISA field was unknown on both. The YUV rows reported NEON and AVX2 respectively. Packed NV12 and I420 on M5 retained the existing NEON path, with ratios of 0.9999 and 0.9933.

## Pipeline

The two revisions ran three sessions each in separate blocks. Each session used 20 warmups and 15 samples of 50 frames in both hot and 64 MiB streaming modes. The per-host cross-revision checksums matched across all 144 rows. All fused Auto runs reported zero allocations. The PF6 ratios below use matched session numbers and p50 times.

| Host | PF6 hot ratio | PF6 streaming ratio | Hot family vs OpenCV | Streaming family vs OpenCV | Individual passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 | 0.3701 | 0.4153 | 3.266× | 3.166× | 0/12 |
| EPYC | 0.2796 | 0.3874 | 1.338× | 1.063× | 3/12 |

On EPYC, PF5 passed both modes and PF6 passed streaming. All 36 fused Auto rows reported AVX2. PF3 streaming was stable but reached only 0.633× against OpenCV. On M5 the same binary repeated all three sessions after local builds stopped. The count of rows above 3% CV changed from 57 to 58 out of 144. Only PF2 streaming passed in the repeat. The repeat is separate from the primary result. These CPU measurements do not establish edge-device performance.

## Internal timing

Each host ran 716 Core and 204 Imgproc comparisons in six alternating pairs. No checksums changed. On [M5](apple-m5/internal/), 577 of 5,515 valid pairs exceeded 8%. Five more pairs had zero-duration contour convexity measurements. The [EPYC](linux-x86-64/internal/) had 94 misses in 5,520 valid comparisons. Three 640×480 U8 Gaussian cases exceeded the limit in all six EPYC pairs. The F64 squared box filter exceeded it in five.

Calibrated diagnostics use six alternating pairs, 15 samples per side and a 1 ms minimum per sample. These controls are independent of the release checks.

- [M5](controls/apple-m5/), [Xeon 8573C](controls/xeon-8573c/) and [EPYC 7763](controls/epyc-7763/) measured the six cases from G17. The 640×480 pyrUp index preparation ratios were 0.1075, 0.1541 and 0.1473 respectively. These times cover only index generation. None of the three hosts reproduced a median slowdown above 8% for same-shape creation, matrix inRange or B packing.
- M5 also includes an earlier 075df85 to 12a6998 comparison, contour self and cross-revision checks, and a [five-case follow-up](controls/apple-m5/g22-focus.csv) on this round's repeated Core misses. All five calibrated medians stayed within the limit. The short measurements still count.
- [M5](controls/apple-m5/), [Xeon 8573C](controls/filters-xeon-8573c/) and [EPYC 7763](controls/filters-epyc-7763/) also ran the [four filter controls](../../../../doc/cvh-p8-g22a.md). The Linux follow-up used 23b10d4 with the same product headers and C++ benchmark source as aca6f66. All 96 Linux self and cross-revision pairs stayed within the limit. The two additional runners used different CPU models from the original EPYC 9V74. The original misses remain open. The historical C3 and C4 keys say 3×3 but the benchmark calls GaussianBlur with a 5×5 kernel.

## Replaying the archive

Each host directory contains forced-mode reports, an environment record, executable digests, internal measurements, candidate Pipeline sessions and a reference directory with both operator builds' runs and the baseline Pipeline CSVs. Both OpenCV dirty flags are preserved. The sibling checkout had an existing ignore-file change and the Linux reference was built inside its checkout. Hostnames and local paths in metadata are normalized. The six upstream mode CSVs use LF line endings. The original Pipeline command is preserved in `collection_command`. Only the output path changes in the replay command.

Run from the repository root. The internal replay prints the release decision. Add `--require-pass` to return exit status 1 on either blocked collection. The Pipeline example writes a separate report under a build directory and leaves this archive intact.

```sh
root=benchmark/opencv_compare/results/2026-12-18-p8-video
python3 -B benchmark/internal/evidence.py "$root/apple-m5"
python3 -B benchmark/internal/evidence.py "$root/linux-x86-64"
d="$root/linux-x86-64"
out=build-perf-candidate/diagnostics/p8-video
mkdir -p "$out"
python3 -B scripts/report_pipeline_proof.py \
  "$d/pipeline-1.csv" "$d/pipeline-2.csv" "$d/pipeline-3.csv" \
  --output-csv "$out/pipeline-aggregate.csv" --output-md "$out/pipeline.en.md"
cmp "$out/pipeline-aggregate.csv" "$d/pipeline-aggregate.csv"
```
