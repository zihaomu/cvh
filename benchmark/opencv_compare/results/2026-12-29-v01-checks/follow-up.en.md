# cvh v0.1 · Verified cases and paired timings

Both hosts retained failures at the 8% limit. All comparisons had valid
timings, the expected cases and matching output checksums. Neither host
passed the full timing check. The [release decision](../../../../doc/p11-release.md#p116-publication-decision)
is recorded separately.

## Results

The control runs used the same candidate binary in both roles, verified
by SHA-256. The version comparison used the pre-P10 headers at
[`0802c8c`](https://github.com/zihaomu/cvh/commit/0802c8ca2cbae2308fdacaef2e8c7e22c35b415b)
and the v0.1 headers at
[`7106b4d`](https://github.com/zihaomu/cvh/commit/7106b4d99eb2831b8705293f7aebc7b2aab490f7).
Both versions ran with the candidate harness. The [OpenCV comparison](../README.md#current-snapshot)
uses a different reference.

| Host and suite | Same binary, pairs over 8% | Cases over in 3/3 | Version pairs over 8% | Cases over in 6/6 |
| --- | ---: | ---: | ---: | ---: |
| M5 Core | [268/2,148](control/apple-m5-core_mat.json) | 3 | [476/4,296](internal/apple-m5-core_mat.json) | 1 |
| M5 Imgproc | [50/612](control/apple-m5-imgproc.json) | 0 | [123/1,224](internal/apple-m5-imgproc.json) | 0 |
| EPYC Core | [72/2,148](control/epyc-9334-core_mat.json) | 0 | [290/4,296](internal/epyc-9334-core_mat.json) | 28 |
| EPYC Imgproc | [2/612](control/epyc-9334-imgproc.json) | 0 | [129/1,224](internal/epyc-9334-imgproc.json) | 18 |

Each version comparison covered 716 Core and 204 Imgproc cases. A pair
misses when the candidate process median exceeds 1.08 times the baseline
process median. Every report returned 1. Control failures show variability
and do not cancel version failures.

| Cases by number of misses | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M5 | 492 | 307 | 85 | 26 | 7 | 2 | 1 |
| AMD EPYC 9334 | 766 | 91 | 9 | 2 | 2 | 4 | 46 |

## What to investigate

The [per-case CSV](follow-up.csv) lists all 47 host and case combinations
over the limit six times plus the five-pair M5 `mixChannels` follow-up.
The [metadata](follow-up.meta.json) records the archive hashes and the
aggregation rule. The [initial review](initial.en.md) interpreted the
frozen `3x3_F32C4` name literally. The [driver](../../../imgproc_header_benchmark.cpp#L697)
passes `Size(5, 5)` and both binaries reported `gauss5x5_ring_f32`.
Keep the original identifier for replay. The table below gives the actual
Gaussian kernel dimensions.

The table shows medians of six process medians per version. Times are
per call. A repeated loss in this executable still needs attribution
before changing an implementation.

| Host and input | Pre-P10 | v0.1 | Pairs over 8% |
| --- | ---: | ---: | ---: |
| M5 · F32 C1 1080p `mixChannels`, reverse mapping | 6.752 ms | 7.745 ms | 5/6 |
| M5 · F32 C1 1080p `Mat::create`, same shape | 16.7 ns | 18.8 ns | 6/6 |
| EPYC · U8 C3 1080p `inRange`, matrix bounds | 4.057 ms | 5.140 ms | 6/6 |
| EPYC · F32 C4 640×480 `GaussianBlur`, 5×5 | 660 µs | 1,090 µs | 6/6 |
| EPYC · U8 640×480 YUV to BGR | 522 µs | 696 µs | 6/6 |
| EPYC · U8 C3 1080p `normalize`, INF, one thread | 291 µs | 419 µs | 6/6 |
| EPYC · U8 C3 1080p `norm`, INF, one thread | 106 µs | 206 µs | 6/6 |

Of the 46 EPYC cases over the limit in every pair, 10 used `norm`
and eight used `normalize`. Inspect their shared reduction first.
For M5, reversing a single channel leaves that channel in place.
Check a multichannel application separately. Keep the
[other cases](internal/epyc-9334-imgproc.json) available for follow-up.

## Reproduce

Use a clean checkout of `7106b4d`, Release, one thread, two warmups,
20 iterations and five repeats with the harness overrides. Apple M5 used
Apple Clang 21. Linux used GCC 13.3 on EPYC 9334 with CPU 24 affinity.
Use `taskset -c 24` before each command on that host.

```sh
bash benchmark/internal/run_header_regression.sh --control --pairs 3 \
  --suite all --profile stable --keep-worktree --output-dir "$PWD/build-perf-paired/control"
bash benchmark/internal/run_header_regression.sh --baseline-ref 0802c8ca2cbae2308fdacaef2e8c7e22c35b415b \
  --pairs 6 --suite all --profile stable --keep-worktree --output-dir "$PWD/build-perf-paired/internal"
```

The archives contain the CSVs, binary hashes, revision and alternating
AB/BA order. Download [M5 control](control/apple-m5.zip),
[M5 version pairs](internal/apple-m5.zip), [EPYC control](control/epyc-9334.zip)
or [EPYC version pairs](internal/epyc-9334.zip). Extract each into its own
directory. Replay with [benchmark_report.py](../../../common/benchmark_report.py)
using `internal --stable --max-slowdown 0.08 --suite core_mat` or
`--suite imgproc`. Supply ordered `--baseline` and `--current` pairs and
add `--control` for the three-pair archives. The reports use filenames
in place of absolute paths. Replaying the EPYC Core version comparison
on macOS changed the last digit of the aggregate geometric mean.
The Linux replay reproduced the original exactly.
