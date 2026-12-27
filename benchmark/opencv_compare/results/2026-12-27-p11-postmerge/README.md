# Post-merge internal comparisons · 2026-12-27

**Hold 0.1.0.** A is [pre-P10](https://github.com/zihaomu/cvh/commit/0802c8ca2cbae2308fdacaef2e8c7e22c35b415b).
B is [main after the F32 merge](https://github.com/zihaomu/cvh/commit/734541064ff85540b724a2a0535fb7a2917bf916).
Both use B's stable harness with their own headers. The [full Auto runs](../README.md#current-snapshot)
compare B with upstream OpenCV instead. Neither comparison times a detector.

## Results

All four comparisons returned 1 with zero validation errors, zero invalid
timings and matching output checksums. A miss means B exceeded 1.08 times
A's median for that specific pair. Repeated means all six pairs missed.

| Host · suite | Pairs 1 through 6, misses in order | Over limit | Repeated cases |
| --- | --- | ---: | ---: |
| M5 · [Core](apple-m5-core_mat.json) | 128, 198, 129, 142, 126, 117 | 840/4,296 | 1 |
| M5 · [Imgproc](apple-m5-imgproc.json) | 22, 33, 31, 24, 14, 10 | 134/1,224 | 0 |
| EPYC · [Core](epyc-9334-core_mat.json) | 54, 44, 39, 36, 37, 38 | 248/4,296 | 24 |
| EPYC · [Imgproc](epyc-9334-imgproc.json) | 18, 24, 21, 18, 21, 18 | 120/1,224 | 17 |

The 640×480 F32 BGR-to-RGB case had no misses in either set of six.
Keep the denominators separate from the earlier F32 branch experiments.
The [retained Core](../2026-12-27-product-auto/retained/stability.en.md)
and [Pipeline](../../../../doc/p11-release.md#post-merge-checks) checks
also remain open.

| Host | Cases missing six times | Median B/A range across those cases |
| --- | --- | ---: |
| M5 | mixChannels (1) | 1.177× |
| EPYC | norm (10) | 1.234–2.017× |
| EPYC | pow (2) | 1.415–1.464× |
| EPYC | normalize (10) | 1.107–1.354× |
| EPYC | inRange (2) | 1.265–1.266× |
| EPYC | threshold (7) | 1.452–1.478× |
| EPYC | pyrDown (5) and buildPyramid (3) | 1.139–1.160× |
| EPYC | F32 BGR-to-YUV (1) | 1.096× |
| EPYC | approxPolyDP (1) | 1.094× |

Core headers are identical across revisions. The harness includes the
umbrella header and the linked executables differ. Timing alone cannot
distinguish placement, system load and other effects. To prioritize
further work, measure a representative application using the affected
operation and retain the existing same-binary controls before attributing
the cost. Keep each failing pair visible.

## Reproduction

Use the [runner](../../../internal/run_header_regression.sh) from B
with a clean checkout containing both commits. Run on Apple M5 with
Apple Clang 21 or on AMD EPYC 9334 with GCC 13.3 and CPU 24 affinity
(`taskset -c 24` on Linux). Both hosts used Release, one thread,
two warmups, 20 iterations and five repeats with the standard case
overrides. The order was AB, BA, AB, BA, AB, BA.

```sh
bash benchmark/internal/run_header_regression.sh \
  --baseline-ref 0802c8ca2cbae2308fdacaef2e8c7e22c35b415b \
  --suite all --profile stable --keep-worktree \
  --output-dir "$PWD/build-perf-paired/release-review"
```

The [M5](apple-m5.zip) and [EPYC](epyc-9334.zip) archives each contain
the 24 original CSVs plus the runner metadata and binary hashes. For
each suite, unzip into an empty folder and replay inside it using
`python3 /path/to/cvh/benchmark/common/benchmark_report.py internal --stable
--max-slowdown 0.08 --suite imgproc` with six ordered pairs of
`--baseline imgproc_s1_baseline.csv --current imgproc_s1_current.csv`
through s6, then `--output-json replay.json`. Use `core_mat` throughout
for Core. The archived JSONs matched the live results after replacing
absolute input paths with filenames.
