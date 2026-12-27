# F32 BGR ↔ RGB on EPYC 9334 and Apple M5

**Keep this patch on the candidate branch.** The 640×480 swap improved
in 24 of 24 comparisons. Both internal suites still returned 1 under the
8% per-pair rule. The [previous experiment](../2026-12-25-p11-layout/README.md#candidate-retest)
used two scalar pixels per iteration. This candidate uses eight pixels in
the AVX2 kernel and four with Universal Intrinsics. No global ISA flag was
added. The OpenCV reference uses [`d48bf69`](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).

## Swap latency

Each latency is the median of six runs in microseconds. Savings use
`1 − median(B/A)` over paired times. Speedup uses the median of OpenCV
time divided by cvh time in the **same B process**. The internal driver
times cvh alone. The full driver is the source for comparisons with OpenCV.

| Host · driver | A · baseline | B · candidate | Savings | OpenCV | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [EPYC · internal](epyc-9334/internal-swap.csv) | 225.07 | 85.86 | 61.9% | — | — |
| [EPYC · full](epyc-9334/full-swap.csv) | 218.02 | 85.28 | 60.7% | 88.16 | 1.028× |
| [M5 · internal](apple-m5/internal-swap.csv) | 86.47 | 67.85 | 21.5% | — | — |
| [M5 · full](apple-m5/full-swap.csv) | 83.42 | 63.78 | 23.4% | 63.29 | 0.993× |

Both baselines reported scalar dispatch. The candidate reported `avx2`
on EPYC and `opencv_ui` on M5. The full driver observed AVX2 on EPYC
and reported `unknown` ISA on M5. The internal driver records dispatch
only. All other timed cases retained their dispatch. Output checksums
matched for every internal pair. The full driver does not export
per-case output checksums. The separate OpenCV test checks an in-place
strided ROI byte for byte at nine widths, including 640 and 641.

## Whole-suite results

A miss means strictly more than 1.08 times the baseline latency in one
pair. Both sets of counts use the same A runs. No case missed in all
six pairs. The internal results determine the timing gate. Full results
help identify cases to investigate.

| Cases | B vs A misses | C vs A control misses | Runs | Metadata |
| --- | ---: | ---: | --- | --- |
| [EPYC · internal](epyc-9334/internal.csv) | 49/1,224 | 26/1,224 | [ZIP](epyc-9334/internal.zip) | [JSON](epyc-9334/internal.meta.json) |
| [EPYC · full](epyc-9334/full.csv) | 52/2,214 | 38/2,214 | [ZIP](epyc-9334/full.zip) | [JSON](epyc-9334/full.meta.json) |
| [M5 · internal](apple-m5/internal.csv) | 114/1,224 | 96/1,224 | [ZIP](apple-m5/internal.zip) | [JSON](apple-m5/internal.meta.json) |
| [M5 · full](apple-m5/full.csv) | 119/2,214 | 132/2,214 | [ZIP](apple-m5/full.zip) | [JSON](apple-m5/full.meta.json) |

On EPYC the 640×480 adaptive threshold missed in five full pairs
(median 1.1995×). On M5, Bayer demosaicing (1.1262×) and the convexity
check (1.5000×) missed in five full pairs. The largest internal counts
were four misses for sparse connected components on EPYC and four for
filter2D and Gaussian blur on M5. The controls also exceeded the limit,
but cannot explain individual misses or waive them. Retest these cases
in isolation before accepting the patch.

## Measurement and replay

- A and C are independent executions of the same baseline binary. Its
  digest matches the [earlier baseline](../2026-12-25-p11-gates/README.md#isolated-product-experiments).
  Product inputs and benchmark sources match cvh `13902c2`. B used the
  [candidate header](../../../../include/cvh/imgproc/detail/cvtcolor_rgb_gray.hpp)
  from `1545fef`. Measurements used the same CMake Release flags, enabled
  optimization and the [same host configurations](../README.md#builds-and-reproduction).
- Six rounds rotated ABC, CBA, CAB, BAC, ACB and BCA, one process per
  letter. EPYC used CPU 24 for internal and CPU 40 for full, on separate
  sockets. The runs overlapped on the shared host, with test compilation
  on other cores during parts of the measurement. M5 used the default
  scheduler and ran the suites sequentially. Each benchmark used one thread.
- Internal uses stable Imgproc with two warmups, 20 iterations and five
  repeats. Convexity uses the frozen 4,096-call batch. Full uses cvh Auto,
  two warmups, 10 iterations and five repeats. Internal retains 204 valid
  cases and full retains 369. Each inventory also has one unsupported case.
- Each ZIP contains 18 unmodified timing CSVs and `timing.json` with
  flags, binary and CSV hashes, order, timestamps, load and swap rows.
  The small swap tables report milliseconds. For the full diagnostics
  compare `cvh_ms` for the same case and round. All recorded ratios
  use unrounded CSV values for decisions.

Extract one host's `internal.zip` into a new directory under a build tree.
Set `work` to that directory. Replay both checks in Bash. Each returns
1 for valid comparisons with misses. Exit code 2 means invalid data.

```bash
for role in b c; do
    args=()
    if [[ $role == c ]]; then args+=(--control); fi
    for i in 1 2 3 4 5 6; do
        args+=(--baseline "$work/internal/s${i}a.csv"
               --current "$work/internal/s${i}${role}.csv")
    done
    result=0
    python3 -B benchmark/common/benchmark_report.py internal --stable \
        --suite imgproc "${args[@]}" || result=$?
    test "$result" -eq 1 || exit 1
done
```
