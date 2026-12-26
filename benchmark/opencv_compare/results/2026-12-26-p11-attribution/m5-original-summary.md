# M5 original binaries · paired medians

The Accumulate repeat median is **1.168452628×**, or 1.168× to three
decimal places. This corrects the 1.169× display in the
[first summary](https://github.com/zihaomu/cvh/blob/38db573c31fa16c88ce689ee7aa4dd27fd40fc72/benchmark/opencv_compare/results/2026-12-26-p11-attribution/README.md).
The 4/6 candidate misses and all timing decisions are unchanged.

| Series | Case | Candidate B/A | Control C/A | B misses | C misses |
| --- | --- | ---: | ---: | ---: | ---: |
| First | Bayer | 1.036554× | 0.997508× | 2/6 | 1/6 |
| First | Accumulate | 0.963221× | 0.893542× | 3/6 | 1/6 |
| First | F32 BGR → RGB | 0.732178× | 0.965647× | 1/6 | 1/6 |
| Repeat | Bayer | 1.170908× | 1.072998× | 4/6 | 3/6 |
| Repeat | Accumulate | 1.168453× | 1.105309× | 4/6 | 3/6 |
| Repeat | F32 BGR → RGB | 0.798323× | 0.999978× | 0/6 | 2/6 |

Divide the [paired timings](m5-original.csv) before rounding. Average
the third and fourth sorted ratios for each set of six. Count individual
ratios strictly above 1.08. The [CSV](m5-original-summary.csv) also
counts overlaps with OpenCV slowdowns and machine activity separately.
See the [input hashes](m5-original-summary.meta.json) and
[measurement conditions](README.md#m5-on-the-original-links).
