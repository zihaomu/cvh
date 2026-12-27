# Which operations still slow down with the F32 channel swap?

**Keep [PR #27](https://github.com/zihaomu/cvh/pull/27) in draft.** Both internal timing checks
returned 1. Across the two hosts and both drivers, the 640×480 F32 swap
improved in another 24 of 24 pairs. This study leaves product code, compiler
flags, the stable inventory and the 8% threshold unchanged.

Of 259 host and driver cases with a miss in the [first study](../2026-12-26-p11-f32-swap/README.md),
137 missed again. Sixteen missed at least three times in that study. Eight
of the sixteen did so again. Only EPYC adaptive threshold missed at least
three times in both full-inventory studies and again in isolation on
its original host. At matched box mean offsets it missed 0/24.
The unresolved M5 full-driver cases are Bayer demosaicing and accumulate.

## Original executables run sequentially

A is the baseline, B the F32 swap candidate and C another process running
A. All eight executable digests match the first study. Each row has six
independent triplets. A miss is one measured time strictly above 1.08 times
its A time. The earlier flags and single-thread inputs are unchanged.
This time each host completed internal before starting full, with no
concurrent test build. The order was BCA, ACB, BAC, CAB, CBA, ABC.
EPYC used CPUs 24 and 40 respectively. M5 used its default scheduler.

| Host · driver | B misses | C misses | Prior cases with another miss | F32 B/A | Files |
| --- | ---: | ---: | ---: | ---: | --- |
| [EPYC · internal](epyc-9334/internal.csv) | 36/1,224 | 31/1,224 | 12/40 | [0.353](epyc-9334/internal-swap.csv) | [Metadata](epyc-9334/internal.meta.json) · [Raw](epyc-9334/internal.zip) |
| [EPYC · full](epyc-9334/full.csv) | 108/2,214 | 71/2,214 | 15/42 | [0.395](epyc-9334/full-swap.csv) | [Metadata](epyc-9334/full.meta.json) · [Raw](epyc-9334/full.zip) |
| [M5 · internal](apple-m5/internal.csv) | 121/1,224 | 256/1,224 | 41/88 | [0.777](apple-m5/internal-swap.csv) | [Metadata](apple-m5/internal.meta.json) · [Raw](apple-m5/internal.zip) |
| [M5 · full](apple-m5/full.csv) | 352/2,214 | 297/2,214 | 69/89 | [0.806](apple-m5/full-swap.csv) | [Metadata](apple-m5/full.meta.json) · [Raw](apple-m5/full.zip) |

All internal checksums matched. The original full driver reports routes
and times without per-case output checksums. The F32 swap used AVX2 on
EPYC. M5 reported `opencv_ui` with unknown observed ISA. No other route
changed. M5 internal round five alone had 102 of 204 misses in the
same-binary control. A noisy control cannot waive a candidate failure.

## Single-case measurements

All 16 cases ran on **each** host. The table selects the host where each
case originally met the three-miss criterion. Miss counts are out of six.
Ratios are medians of per-round B/A times. The last column counts C/A
misses in isolation. Internal uses the median of five repeats. Full uses
the minimum, with the original microbenchmark exceptions. Each diagnostic
process times just one case and retains the original input construction,
implementation, sampling, output probe and applicable upstream checks.

| Host · driver | Case | First misses | Serial misses | Serial B/A | Alone misses | Alone B/A | Control misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EPYC · internal | NV21 to RGB · 1280×720 | 3 | 0 | 1.001 | 0 | 0.995 | 0 |
| EPYC · internal | connectedComponents sparse 8 · 320×240 | 4 | 3 | 1.083 | 0 | 0.917 | 0 |
| EPYC · full | subtract U8 C1 · 640×480 | 3 | 4 | 1.155 | 0 | 0.896 | 0 |
| EPYC · full | subtract U8 C3 · 641×479 | 3 | 4 | 1.099 | 0 | 0.986 | 0 |
| EPYC · full | adaptiveThreshold mean 11 · 640×480 | 5 | 6 | 1.207 | 6 | 1.225 | 0 |
| M5 · internal | GaussianBlur 5×5 · 640×480 | 4 | 2 | 1.023 | 1 | 0.973 | 2 |
| M5 · internal | warpPerspective U8 C3 · 640×480 | 3 | 0 | 1.020 | 1 | 1.035 | 4 |
| M5 · internal | filter2D 3×3 · 640×480 | 4 | 1 | 1.019 | 4 | 1.254 | 2 |
| M5 · internal | threshold binary U8 · 1280×720 | 3 | 1 | 1.041 | 1 | 0.758 | 1 |
| M5 · full | GEMM packed B · 32×512×64 | 3 | 2 | 1.012 | 1 | 0.995 | 2 |
| M5 · full | remap fixed U8 C3 · 1280×720 | 3 | 1 | 1.039 | 0 | 1.002 | 0 |
| M5 · full | ellipse 7×7 | 4 | 3 | 1.070 | 0 | 1.000 | 0 |
| M5 · full | accumulate U8 to F32 | 3 | 4 | 1.204 | 1 | 0.991 | 2 |
| M5 · full | accumulateProduct U8 to F32 | 3 | 2 | 1.005 | 1 | 0.987 | 1 |
| M5 · full | Bayer BG to BGR · 640×480 | 5 | 5 | 1.182 | 0 | 0.986 | 0 |
| M5 · full | isContourConvex · 16,384 points | 5 | 3 | 1.250 | 2 | 0.918 | 1 |

An isolated executable has a different link layout. The single-case test
can expose a dependence on context, but cannot by itself identify which
part of that context matters. The controls below test specific causes.

- [EPYC results](epyc-9334/focus.csv) · [Metadata](epyc-9334/focus.meta.json) · [Raw](epyc-9334/focus.zip)
- [M5 results](apple-m5/focus.csv) · [Metadata](apple-m5/focus.meta.json) · [Raw](apple-m5/focus.zip)

## EPYC adaptive threshold

The serial full benchmark took 135.02 µs on A and 163.12 µs on B. In
isolation these became 131.95 and 161.82 µs. Both revisions selected
`opencv_ui` and the same rolling U16 box mean with a scalar tail. The
driver reported unknown ISA. The operation uses the [11×11 local mean](../../../../include/cvh/imgproc/adaptive_threshold.h)
from [`box_mean_u8c1`](../../../../include/cvh/imgproc/detail/box_filter_impl.hpp).

### Move just the box mean

Link the **same isolated objects** four times per revision. In each set,
only the address of `box_mean_u8c1` changed among the recorded function
symbols. All other 16,238 A and 16,240 B symbol addresses and sizes
stayed fixed, including the entry point for adaptive threshold. The
4,035-byte box mean text section had the same pre-relocation SHA-256 on
both sides. Each row gives median adaptive-threshold time in µs for six
triplets. The offset is the box mean entry address modulo 64.

| Offset | A | B | C | Median B/A | B misses | C misses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 130.97 | 131.30 | 131.40 | 1.0024 | 0 | 0 |
| 16 | 160.92 | 161.27 | 160.97 | 1.0018 | 0 | 1 |
| 32 | 131.43 | 131.49 | 131.42 | 1.0001 | 0 | 0 |
| 48 | 132.93 | 132.86 | 133.05 | 0.9994 | 0 | 0 |

Moving the function from 0 to 16 added about 30 µs in **both** builds.
This reproduces the cost without changing the F32 swap. The test identifies
a placement effect on this EPYC and GCC build. It does not establish the
underlying processor mechanism or justify a global alignment flag.

The [matched offsets](epyc-9334/box.csv), [metadata](epyc-9334/box.meta.json)
and [raw files](epyc-9334/box.zip) include four GNU ld fragments and
symbol manifests. Pass one fragment at a time with `-Wl,-T,positionN.ld`
when linking the isolated full driver. Each fragment places only the
box mean section in a 64-byte aligned region before `.text`. Run
`CVH_FOCUS=ADAPTIVE_THRESHOLD` on CPU 40 in the archived order. The ZIP
stores one symbol list per revision. Substitute each recorded box entry
and sort the list to check the four inventory hashes.

### Cross-check against the original full driver

The original A and B entries were at offsets 48 and 16. Relinking A
moved the expensive position to A as well. At offset 16 A took 162.76 µs
and B took 162.06 µs. At all other offsets, the six-run medians were
131.45–135.68 µs. See [addresses](epyc-9334/layout-addresses.csv),
[metadata](epyc-9334/layout-addresses.meta.json) and [raw runs](epyc-9334/layout.zip).

The standard [GCC layout replay](../../../internal/gcc_layout.py)
returned **2** for these 48 full runs. It requires an identical route
across revisions. F32 BGR-to-RGB changed from scalar to AVX2, including
its kernel and observed ISA fields. We preserved that rejection. Each
run matched all 370 identities and routes of its own revision. The
address table reports the adaptive-threshold measurements within each
revision only. It supplies no cross-version gate verdict.

### Other EPYC controls

The [isolated layout runs](epyc-9334/placement.csv) used the same padding
procedure on the single-case objects. The [metadata](epyc-9334/placement.meta.json)
and [raw ZIP](epyc-9334/placement.zip) cover all 432 processes with actual
addresses and hashes. Each case has four layouts and six A/B/C triplets
per layout. Adaptive threshold ranged from 0.820× to 1.216×. Sparse
connected components had 0/24 misses and NV21 had 1/24. The two subtract
cases had 8/24 and 3/24 misses. Both had layouts with no misses.

An additional cross-host finding was EPYC binary threshold. It missed
6/6 in the isolated run even though it missed 0/6 in the serial inventory.
A follow-up on the same isolated objects produced 6, 6, 0 and 0 misses
with median B/A values of 1.479, 1.455, 0.685 and 0.686. Keep these
measurements separate from the M5 case that triggered the check.

## M5 controls

- **Process warmup.** With two warmups, isolated filter2D missed four
  times and had a 1.254 B/A ratio. Increasing only the warmup count to
  2,000 on the same executables gave 1.003 and zero misses. GaussianBlur
  and warpPerspective also had zero misses. Threshold and connected
  components each had one. These [diagnostic runs](apple-m5/preheated.csv)
  use different warmup settings and cannot replace the gate.
  [Metadata](apple-m5/preheated.meta.json) · [Raw](apple-m5/preheated.zip)
- **Short timers.** The original full driver prints six decimal places
  in milliseconds, so 2 and 3 ns look 50% apart. Using 12 places, the
  isolated convexity case missed twice. The separate long batch increased
  100 iterations to 409,600 at two warmups and three repeats. It measured
  2.230 and 2.193 ns per call for A and B, with zero misses. Ellipse
  construction also had zero long-batch misses. Keep the original micro
  results. This experiment cannot recover their unrounded values.
- **Bayer demosaicing.** B missed 14/18 across the first study, serial
  repeat and the unpadded comparison below. It missed 0/6 in isolation.
  The crossover moved the function from offset 12 to 0 in A and from 0
  to 12 in B, modulo 64. With both entries at 0 there was one miss. With
  both at 12 there were five. Matching that offset alone did not resolve
  the issue. Accumulate also needs a full-driver check, with three misses
  at matched offset 12. Investigate the preceding workload and buffer
  reuse before changing either kernel.

The [M5 crossover](apple-m5/placement.csv) used existing full comparison
objects. Insert 52 or 12 bytes of ARM64 NOPs before the Phase 1 header
object on A or B, respectively. The suffix denotes padding in bytes.
The first name in each [metadata](apple-m5/placement.meta.json)
comparison is the numerator. All 24 [raw runs](apple-m5/placement.zip) kept the
original inventory. Digests, actual symbol locations and order are recorded.

## Reproduction

1. Use the [original configurations](../2026-12-26-p11-f32-swap/README.md#measurement-and-replay)
   for `13902c2` and `1545fef`. Extract either new `internal.zip` into an
   empty directory under a build tree. Follow the linked replay commands
   with that directory as `work`. Verify both candidate and control.
2. For isolation, apply `diagnostic.diff` from either `focus.zip` only
   to scratch copies of the benchmark sources. Compile the four changed
   translation units with the corresponding CMake Release flags and
   original include directories. Relink with the unchanged OpenCV backend
   objects and libraries. Set `CVH_FOCUS` to the recorded key and use the
   archived driver flags. For the two `.long` rows, remove that suffix
   and set `CVH_LONG_BATCH=1`. Leave it unset otherwise.
3. The session manifests record process order, binary and CSV hashes.
   The two single-case sets use all six permutations, rotating the
   starting permutation by case. Internal hashes match the original
   full-inventory rows. The isolated full driver records a post-timing
   matrix hash or the convexity return value. These matched across A, B
   and C. A matching output does not establish timing stability.
