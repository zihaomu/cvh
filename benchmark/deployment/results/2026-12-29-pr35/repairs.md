# P12.8.3 · Core repair experiments

## Why Normalize stayed unchanged

The [single-function data](epyc-9334/norm-placement.zip) isolate
the EPYC `try_norm` function on CPU 24. The four links of each build
hold all other named text symbols fixed while changing the entry
address modulo 64 to 0, 16, 32 and 48. The 1,576 normalized
instructions match the full binaries. Use `range_sha256` in
`ranges.json` for the function's exact range. The older `body`
field can include alignment padding.

| 1920×1080 U8 C1, one thread | B(0)/A(48) | B(48)/A(0) | B/A at same offset | Matched misses |
| --- | ---: | ---: | ---: | ---: |
| Infinity norm | 1.933 | 0.510 | 0.991–0.996 | 0/24 |
| Normalize, infinity norm | 1.308 | 0.756 | 0.993–1.000 | 0/24 |

Each cell uses six paired rounds per offset. Compare like-numbered
rounds in `sessions.csv`, using the files under `raw`. Only rows
with term `8try_normER` support these figures. The focused build
with `CVH_FOCUS=1` changed the generated reduceArgMin function
in **both** binaries. Its samples are retained and excluded from
causal conclusions. The Normalize diagnostic supports a placement
effect. It grants no exception for the default links.

## Search for the first U8 minimum

The [Core review](core.md) identified one 24/24 loss. The original
SIMD implementation updates an index per lane as it scans the row,
then compares the winning lanes and tail. Caching strides and changing
the lane update in isolation both left a large loss. Neither result
establishes an individual call as the cause.

The table compares each trial to `07e5882`. Ratios below one are faster.
The screen is one full 716-case run per build, so it guides selection
only. The last two columns show the worst six-round median across
32 U8 ROI cases. Each rejected search had at least one slower
distribution in all six comparisons on one or both hosts.

| Trial | EPYC 1920×1080 screen | Worst U8 on EPYC | Worst U8 on M5 | Decision |
| --- | ---: | ---: | ---: | --- |
| Cached strides | 1.111 | — | — | Reject after screen |
| Conditional lane selection | 1.128 | — | — | Reject after screen |
| Compare whole blocks | 0.248 | 1.329 | 7.429 | Reject on descending rows |
| x86 mask scan | 0.885 | 1.445 | — | Reject on descending rows |
| Find either end after row reduction | 0.110 | 1.624 | 1.842 | Reject on descending last maximum |
| Winning block | 0.204 | 1.597 | 1.619 | Reject on descending and flat rows |
| First U8 index only | 0.102 | 1.198 | 0.897 | Keep [#37](https://github.com/zihaomu/cvh/pull/37) separate and unmerged |

## First-index candidate

[98bfda8](https://github.com/zihaomu/cvh/commit/98bfda8049aebaa33c628d7211beac54f7cdfa4f)
is based on the exact #35 product at 1125fa8. It reuses the existing
row reduction to find a byte that must occur in a nonempty U8 row.
A bounded `memchr` then returns its first index. The scalar fallback,
other depths and last-index logic keep their existing algorithms.
No architecture-specific branch or compiler option was added.

The six-round A/B/C series below uses the main-equivalent baseline
twice and #37 as B. B/A gives median elapsed time ratios. The three
U8 reduceArgMin columns cover axis 1, first, C1. All 36 of these
pairs passed the 8% check. All full-suite misses remain in the files.

| Host | 32×32 | 640×480 | 1920×1080 | All B/A misses | All C/A misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 | 0.267 | 0.306 | 0.272 | 582/4,296 | 539/4,296 |
| EPYC | 0.235 | 0.109 | 0.101 | 301/4,296 | 118/4,296 |

**Hold the patch.** On M5 the two U8 1920×1080 C1 row-minimum
variants had ratios of 1.091 and 1.085 with 3/6 misses each.
No M5 case missed all six. EPYC had 24 cases with six misses,
including all four 1920×1080 F32 C1 row extrema variants at
1.234–1.238. At 640×480 the four F32 ratios were 1.196–1.222,
each missing five or six pairs.

The EPYC F32 `reduce_axis1` body grew from 5,612 bytes in #35
to 5,634. Its minps and maxps loops changed from seven instructions
with an integer induction variable to five with a pointer comparison.
The shared helper also rewrites the full-vector bound to avoid signed
overflow. See `p128-core-asm` in the EPYC archive. The changed
instructions rule out assuming a pure relocation. They do not prove
which change caused the slowdown.

### Input distribution and second check

In the initial six-round ROI probes, U8 first-index medians ranged
from 0.181 to 0.717 on M5 and 0.070 to 0.766 on EPYC. M5 had
0/96 misses and EPYC 1/96. The EPYC last maximum on descending rows
had 5/6 misses at 1.198. The F32 first maximum on those rows had
6/6 misses at 1.309. These are distinct from the full-suite
F32 value reductions above.

The second probe rotates three builds in each round. The table uses
#35 as the denominator to isolate the effect of adding #37.
The range covers 16 medians. The last two columns show ratios at
width 1920 with descending values.

| Host | U8 first | Misses | U8 last maximum | F32 first maximum |
| --- | ---: | ---: | ---: | ---: |
| M5 | 0.178–0.694 | 0/96 | 0.831 | 1.034 |
| EPYC | 0.068–0.891 | 0/96 | 1.212 | 1.294 |

The last two EPYC cases missed 4/6 and 5/6 pairs against #35.
Against the original build the same repeat gave 1.210 and 1.305,
both at 5/6. The losses persist with either reference. The 0/96
counts describe only U8 first indices against #35.

### Correctness and compile cost

The stride and selection trials each passed 15/15 tests on each
host with optimization on and off. Adding the first-index ROI test
gave 16/16 in each configuration for #37. Both hosts also passed
the original 48 OpenCV differential tests and two extra runs of
`core_reduce_arg_matches_upstream` with 65 and 1921 columns. The
maintained width 13 is too short for the U8 SIMD branch on these
machines. The two additional widths were diagnostic only. GCC
warned about the existing four-element multi-channel extrema array.
The dispatch guard in `try_reduce` rejects channel counts outside
1–4 before entering that implementation.

Four same-host rounds use the [consumer setup](../2026-12-28-gcc-inlining/README.md).
The archived `p128-first-compile` data reuse the earlier harness.
Here `main` is the original, `p126` is the earlier compilation
candidate and `p127` is **#37**. Compare the include hashes in
`meta.json`. Each pair in the table gives original → #37 in seconds.
All 48 preprocessing outputs matched the frozen digest.

| Host | Bare include | BGR to RGB | Fixed preprocessing |
| --- | ---: | ---: | ---: |
| M5 | 1.16 → 0.69 | 3.36 → 1.62 | 4.07 → 2.11 |
| EPYC | 5.07 → 1.54 | 7.22 → 2.62 | 3.53 → 3.30 |

## Reproduction

[Individual source patches and ROI probe](experiments.zip) ·
[M5 trials](apple-m5/trials.zip) · [EPYC trials](epyc-9334/trials.zip)

Each patch applies separately to the headers at `1125fa8` using
`git apply`. The `first` patch includes the new ROI regression test
and expected Core counts. `p127-static` is the unchanged draft.
Use the [Core profile](core.md#reproduction) for each screen. All
716 comparable rows retain their checksums. Run the full review with
`python3 -B ../../../internal/attribution.py --driver core_mat --runs ROOT/p128-first-abc --output NEW.json`
from this report directory where ROOT denotes the extracted folder.
Both hosts return 1 for the recorded misses. The x86 mask version
was tested only on EPYC.

For the supplementary probe, compile the archived source against
each tree with `c++ -O3 -DNDEBUG -std=c++17 -Iinclude -Iinclude/cvh/3rdparty/opencv_intrin -Ibenchmark patterns8.cpp`.
Run one thread on M5 and pin to CPU 24 on EPYC. Follow the execution
order recorded in each `runs.csv`. Compare each median_ms to the
baseline in the same folder and zero-based round. The probe checks
every result against forced scalar execution. The reported dispatch
is `opencv_ui` for the optimized rows. No additional ISA is inferred.

Each run covers 64 cases. Types 0 and 4 mean U8 and F32.
Use a non-contiguous ROI starting one element into a row, widths
33 and 1920 with 512 and 128 rows respectively. Patterns 0–3 are
constant 7, seeded random bytes, descending values with ties, and
zero every 31 columns with 253 elsewhere. Test both extrema and
both index directions. These probes supplement the full suite.
They cannot replace it.
