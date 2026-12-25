# P11 paired performance checks · 2026-12-25

**Release still blocked.** Exit 1 records measured misses and exit 2
indicates invalid evidence. The limit applies separately to each
comparison. Three or more pairs that all exceed the limit identify a
case for investigation. They do not establish a cause by themselves.

## Same-binary controls

Each host ran two independent processes with the exact same executable
in each pair. The Core runs used the frozen [P11 harness](https://github.com/zihaomu/cvh/commit/5313fc211f292899957a362a2f67ade99303a779)
for direct comparison with the [previous review](../2026-12-25-p11-regressions/README.md).
The Imgproc control exercised the new [paired runner](https://github.com/zihaomu/cvh/commit/996b8078b75dbcd3fb3e157e87dc2f56db3ff7df)
with `--control --profile stable --suite imgproc --pairs 3`.

| Host and suite | Comparisons | Over 8% by pair | Over 8% total | In all three pairs |
| --- | ---: | ---: | ---: | ---: |
| [M5 Core](apple-m5/control/) | 2,148 | 30 / 79 / 275 | 384 | 2 |
| [EPYC Core](epyc-9334/control/) | 2,148 | 30 / 19 / 12 | 61 | 1 |
| [M5 Imgproc](apple-m5/imgproc-control/) | 612 | 20 / 17 / 34 | 71 | 1 |

All controls kept case identities, dispatch and output checksums stable.
Even with identical instructions, M5 `hasNonZero` and `reduce` and EPYC
wide GEMM exceeded the limit in all three Core pairs. F32 gray-to-BGR exceeded it in all
three M5 Imgproc pairs. A control failure
calls for a quieter host or an independent build before attributing the
effect to a code change. It never cancels a failure in a version comparison.

## Retained Core

All three [M5 runs](apple-m5/retained/) on `996b807` recorded 76 matching
output checksums and NEON routes. [66 cases](apple-m5/retained/stability.en.md)
exceeded 5% spread, measured as (max − min) / min across three cvh times.
The shared machine cannot establish isolated ARM64 stability. OpenCV
`d48bf69` had the same local `.gitignore` change as the [full comparison](../README.md#builds-and-reproduction).
Paths and host labels in the metadata are relative or normalized.

## EPYC recheck against pre-P10

The [18 Imgproc sessions](epyc-9334/pre/) used all six orders of three
binaries. `pre` used [pre-P10 headers](https://github.com/zihaomu/cvh/commit/0802c8ca2cbae2308fdacaef2e8c7e22c35b415b).
`baseline` used [current headers](https://github.com/zihaomu/cvh/commit/b909b5c0844633f54e6cd96eeee582cc275389fa).
`candidate` used the isolated four-pixel experiment below. Each binary ran
twice in each position on CPU 24. All used the Imgproc driver from
[996b807](https://github.com/zihaomu/cvh/commit/996b8078b75dbcd3fb3e157e87dc2f56db3ff7df).
The [metadata](epyc-9334/pre/meta.json) lists the order, binary hashes, input
digests and separate comparisons. Every product checksum matched.

The current headers exceeded 1.08 times pre-P10 latency in 137/1,224
comparisons. Of the original 12 six-pair misses, six exceeded the limit in
all six pairs again and six did so in five. The 1080p threshold moved from
five to six misses. Ratios below are medians of six paired times from this
recheck. The last column compares the four-pixel experiment with pre-P10.

| Operation | Shape | Current / pre | Misses | Four / pre |
| --- | --- | ---: | ---: | ---: |
| F32 BGR to RGB | 640×480 | 1.8003 | 6 | 1.0120 |
| U8 binary threshold C1 | 640×480 | 1.4951 | 6 | 1.5055 |
| U8 binary threshold C3 | 640×480 | 1.4503 | 5 | 1.4495 |
| U8 binary threshold C1 | 1280×720 | 1.4637 | 5 | 1.4713 |
| U8 binary threshold C1 | 1920×1080 | 1.4714 | 6 | 1.4683 |
| U8 C1 pyrDown | 640×480 | 1.1565 | 6 | 1.1506 |
| U8 C1 pyrDown, recreate | 640×480 | 1.1466 | 6 | 1.1501 |
| U8 C1 pyrDown, precomputed kernel | 640×480 | 1.1531 | 6 | 1.1535 |
| U8 C1 pyrDown | 1280×720 | 1.1522 | 5 | 1.1540 |
| U8 C1 pyrDown | 1920×1080 | 1.1622 | 5 | 1.1569 |
| U8 C1 buildPyramid | 640×480 | 1.1456 | 6 | 1.1542 |
| U8 C1 buildPyramid | 1280×720 | 1.1505 | 5 | 1.1541 |
| U8 C1 buildPyramid | 1920×1080 | 1.1530 | 5 | 1.1569 |

F32 swapped the three color channels with a general runtime index after
P10.2. Constant offsets and grouped loads recover its earlier throughput.
The four-pixel experiment also slowed both nearest-neighbor resize cases
in all six pairs against the current headers, by 11.36% and 11.61%.
This confirmed both resize misses from the separate paired experiment.

The U8 threshold and pyramid headers did not change between these revisions.
In GCC 13.3 `objdump --no-show-raw-insn` output, the two U8 threshold
dispatch bodies had the same 1,690 instructions after normalizing addresses
and PC-relative displacements. Their entry addresses differed. The U8
downsample kernel had one call site for the vertical accumulation helper
before P10 and two with the current headers. Code placement and inlining
are plausible contributors. Neither observation alone proves causation.
The [original full-profile checks](../2026-12-25-p11-regressions/README.md#interpreting-the-misses)
show why the internal and OpenCV-backed timings need separate review.

All new internal Imgproc files recorded positive medians for
`IS_CONTOUR_CONVEX` with 4,096 calls per batch. The earlier invalid
measurements remain in their original archive.

## Replay

Use Bash at the repository root. Set `host`, `group`, `suite` and `pairs`
to the desired row. Use `--control` only for same-binary comparisons.
For the EPYC recheck, set `group=pre`, `pairs=6`, `suite=imgproc` and
`options=()`. Change the filename suffixes to the two roles under review
(`pre`, `baseline` or `candidate`).

Internal runs use single-thread Release builds with optimization enabled,
two warmups and five samples of 20 calls each. The updated Imgproc harness
batches 4,096 calls for `IS_CONTOUR_CONVEX`. The hosts used Apple Clang 21
on M5 and GCC 13.3 on EPYC 9334, with Linux processes pinned to CPU 24.

```bash
root=benchmark/opencv_compare/results/2026-12-25-p11-gates
host=apple-m5
group=control
suite=core_mat
pairs=3
d="$root/$host/$group"
options=(--control)
for ((i=1; i<=pairs; ++i)); do
  options+=(--baseline "$d/${suite}_s${i}_baseline.csv"
            --current "$d/${suite}_s${i}_current.csv")
done
out=$(mktemp -d)
python3 -B benchmark/common/benchmark_report.py internal --stable \
  --suite "$suite" "${options[@]}" --output-md "$out/report.md" --output-json "$out/report.json"
python3 -B benchmark/opencv_compare/csv_to_markdown.py \
  --retained-runs "$root/apple-m5/retained" --output "$out/stability.en.md"
```
