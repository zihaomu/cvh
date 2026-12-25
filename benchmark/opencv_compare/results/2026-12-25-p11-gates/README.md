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

## Isolated product experiments

The [header diffs and hashes](variants.json) apply to `b909b5c`. Each
experiment used the unchanged `996b807` benchmark sources for both binaries.
The controls above show how easily timings drift. These tests preserve all
misses, including those outside the edited code. Any repeatable collateral
slowdown warrants investigation before merging.

- **Four** uses constant channel offsets for three-channel output and groups
  four F32 pixels on GCC x86-64. Its EPYC `findContours` latency rose 10.1%
  in the full comparison, exceeding the limit in each of six pairs.
- **Two** confines the constant offsets to F32 swaps and groups two pixels
  on GCC x86-64. Four U8 threshold cases exceeded the limit in every EPYC
  full pair. The 640×480 case was 25.5% slower.
- **Combined** adds two-vector U8 threshold batches and specializes the
  vertical pyramid filter for upsampling and downsampling. The EPYC internal
  640×480 threshold and pyramid times fell about 20%, but three F32
  Gaussian blur cases regressed in every internal pair. The historical
  `3x3` names for these blur cases refer to a 5×5 kernel.
- **Compact** replaces the vertical filter specialization with one loop
  that rounds and packs half a byte vector at a time. The EPYC full
  three-level pyramid time fell 17%. Five other cases exceeded the limit
  in all three full pairs on each host.
- **Pyramid** isolates that shorter loop with the original color and
  threshold code. The three-level pyramid time fell 16.6% in the EPYC
  full harness. `checkRange`, `patchNaNs` and axis-0 `reduceArgMax` each
  exceeded the limit in all three pairs on that build. Internally its
  pyramid latency fell 23.2%, with 23 misses and no six-pair misses in
  the whole EPYC suite. The unchanged U8 threshold fell 33.0% in the
  internal build yet stayed within 0.3% in the full harness. Do not count
  that change as a threshold optimization.

Each table links to the per-case times and shows the number of comparisons
over 8% and the number of cases over 8% in **every** pair. The last three
columns are median candidate / baseline ratios for 640×480 F32 BGR-to-RGB,
U8 C1 binary threshold and U8 C1 three-level pyramid. Internal measurements
use per-process medians. The full harness uses the best cvh time in each
process while running its usual comparisons against OpenCV `d48bf69`.
Only cvh times enter these paired diagnostics. The full-profile 8% column
is a cross-check using the internal limit.

### Apple M5

| Edit | Harness | Over 8% | Every pair | Swap | Threshold | Pyramid |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Four | [internal](apple-m5/four-internal.csv) | 100/1224 | 0 | 0.7718 | 1.0042 | 1.037 |
| Four | [full](apple-m5/four-full.csv) | 69/1107 | 0 | 0.744 | 1.0008 | 0.9601 |
| Two | [internal](apple-m5/two-internal.csv) | 232/1224 | 0 | 0.7446 | 1.0314 | 1.0104 |
| Two | [full](apple-m5/two-full.csv) | 126/1107 | 0 | 0.7754 | 1.0653 | 1.0318 |
| Combined | [internal](apple-m5/combined-internal.csv) | 85/1224 | 0 | 0.7628 | 0.9903 | 0.9968 |
| Combined | [full](apple-m5/combined-full.csv) | 178/1107 | 2 | 0.7864 | 0.998 | 0.9798 |
| Compact | [internal](apple-m5/compact-internal.csv) | 134/1224 | 0 | 0.7744 | 1.0256 | 0.9 |
| Compact | [full](apple-m5/compact-full.csv) | 408/1107 | 5 | 0.821 | 0.9963 | 0.9668 |
| Pyramid | [internal](apple-m5/pyramid-internal.csv) | 116/1224 | 2 | 0.9753 | 1.0109 | 0.9294 |
| Pyramid | [full](apple-m5/pyramid-full.csv) | 71/1107 | 3 | 1.0397 | 0.9321 | 0.9385 |

### EPYC 9334

| Edit | Harness | Over 8% | Every pair | Swap | Threshold | Pyramid |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Four | [internal](epyc-9334/four-internal.csv) | 37/1224 | 2 | 0.5704 | 0.998 | 1.0035 |
| Four | [full](epyc-9334/four-full.csv) | 89/2214 | 1 | 0.5904 | 1.0011 | 0.9966 |
| Two | [internal](epyc-9334/two-internal.csv) | 80/1224 | 2 | 0.5633 | 0.9996 | 1.0108 |
| Two | [full](epyc-9334/two-full.csv) | 89/1107 | 8 | 0.5463 | 1.2554 | 0.9674 |
| Combined | [internal](epyc-9334/combined-internal.csv) | 139/1224 | 3 | 0.5584 | 0.8042 | 0.7967 |
| Combined | [full](epyc-9334/combined-full.csv) | 56/1107 | 7 | 0.5768 | 0.9947 | 0.9339 |
| Compact | [internal](epyc-9334/compact-internal.csv) | 88/1224 | 5 | 0.5691 | 0.8057 | 0.76 |
| Compact | [full](epyc-9334/compact-full.csv) | 71/1107 | 5 | 0.5891 | 1.0034 | 0.83 |
| Pyramid | [internal](epyc-9334/pyramid-internal.csv) | 23/1224 | 0 | 1.0147 | 0.6696 | 0.7676 |
| Pyramid | [full](epyc-9334/pyramid-full.csv) | 43/1107 | 3 | 1.0024 | 1.0025 | 0.8337 |

## Correctness

The frozen product passed all 236 Imgproc tests on M5, including the
in-place F32 swap test. On both hosts, Four and Two each passed nine color
dispatch tests with optimization enabled and the in-place swap with
optimization disabled. Combined and Compact each passed 24 affected tests
with optimization on and 14 with it off. The pyramid-only build passed
five with optimization on and three with it off. The disabled builds ran
the applicable functional tests. The isolated experiments did not undergo
release validation. All five remain outside the product.

## Method and limitations

The [full comparison settings](../README.md#builds-and-reproduction) apply
with the harness revision above. For internal runs, build
`cvh_benchmark_imgproc_header` with CMake Release and
`CVH_ENABLE_OPTIMIZATION=ON`. Replace just the headers for each candidate,
using separate source and build trees. Run with `--profile stable --warmup 2
--iters 20 --repeats 5`. Each pair starts a fresh process per binary.
Run AB, BA, AB, BA, AB, BA internally and AB, BA, AB for the full harness.
The extra three EPYC Four full pairs ran BA, AB, BA after the first set.
Every internal pair contains 204 valid cases. Full pairs have 369. Each
harness also preserves one unsupported case in its tables.

On EPYC, Four and Two used CPU 24. Combined, Compact and Pyramid used CPU 40
on the other socket. Every pair kept the same affinity. The machines were
shared, with some EPYC jobs running concurrently on different sockets.
Compare each experiment only against its own baseline. Repeated misses on
unrelated operators block these candidates. Their underlying causes remain
unconfirmed.

In each CSV, `1a_ms` and `1b_ms` contain the baseline and candidate times
for pair 1, irrespective of execution order. Other pairs follow the same
convention. `misses` counts exact ratios above 1.08 before rounding.
Each adjacent `.meta.json` contains binary and input hashes, sampling,
order and validation results. The tables keep all paired cvh times per case.
Internal checksums matched. Internal CSVs record dispatch only. The full
harness also records algorithm, kernel route and observed ISA, including
`unknown` when no ISA was observed.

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
