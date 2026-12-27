# P11.3M · C++ Accumulate dispatch

**Keep the second patch for further evaluation. Both experiments failed
the 8% gate.** The second reduced M5 latency by 40.6–52.0% across the four
operations, with no target misses in the full or isolated trials.
EPYC gains ranged from 0.8% to 24.5%. Three EPYC full comparisons
and one isolated comparison exceeded the limit. Both hosts also had
misses elsewhere. The [product header](../../../../include/cvh/imgproc/accumulate.h)
remains unchanged.

## Two small source changes

The four public entry points already know which operation to perform.
The first patch (`dispatch`) passes this operation as a template argument
to the existing implementation. The second (`depth`) also computes the
U8 predicate once before entering the vector loops. Product validates
that the two inputs have identical types. Both patches reuse the same
Universal Intrinsics, scalar path and tails. Neither adds an ISA branch.
The combined diff adds 12 lines and removes 31.

Each value below is the reduction in elapsed time, calculated as
`1 − median(B/A)` over six pairs on that host's full driver. Each
experiment has its own fresh A runs. The two columns cannot be subtracted
to estimate the incremental effect of the depth check.

| 640×480 U8 C1 → F32 | M5 dispatch | M5 depth | EPYC dispatch | EPYC depth |
| --- | ---: | ---: | ---: | ---: |
| Accumulate | 7.6% | 41.4% | 0.9% | 17.3% |
| Square | 30.0% | 52.0% | 1.9% | 24.5% |
| Product | 35.9% | 40.6% | 1.1% | 0.8% |
| Weighted | 24.8% | 47.2% | 0.4% | 21.4% |

The [paired results](accumulate.csv) include all six B/A and C/A
ratios, absolute medians, dispatch and OpenCV comparisons. OpenCV was
still faster in all eight host and operation combinations with the
second patch. Its median time divided by cvh time ranged from 0.458×
to 0.649× on M5 and from 0.367× to 0.471× on EPYC.

**Generated code.** On M5, Apple Clang emitted four `run` functions.
The first Add loop still loads the Mat flags at `0x1001c48ac`. In the
second binary, the U8 path from `0x1001c44dc` to `0x1001c4508` ends
with a single loop branch. This explains how a shorter source can
increase code size. Across the full driver, `__text` grew by 23,016
bytes with dispatch and 20,684 bytes with depth. EPYC `.text` grew by
7,568 and 6,976 bytes respectively. GCC did not emit a standalone
`run` symbol in these binaries. These deltas include layout and inlining
effects throughout the executable.

## M5 cycle check

We reused the [per-call probes](../2026-12-26-p11-call-checks/m5.md)
and the [descriptive bands](../2026-12-26-p11-accumulate/README.md).
Each row covers six processes of 50 measured calls each. Cycle and
instruction counts are medians across process medians. The last two
columns count individual calls. The stock and control processes use
the same executable.

| Accumulate | Cycles | Instructions | ≤ 230k cycles | ≥ 300k cycles |
| --- | ---: | ---: | ---: | ---: |
| A · stock | 256,022.25 | 1,674,917 | 51 | 130 |
| B · dispatch | 181,476.5 | 1,443,554 | 300 | 0 |
| B · depth | 125,105.75 | 982,273 | 300 | 0 |
| C · repeat A | 255,125.75 | 1,674,909.5 | 77 | 102 |

Paired cycle ratios were 0.707× for dispatch and 0.489× for depth.
The unmodified Bayer comparison returned 1.003× and 1.000×.
The [process records](m5-calls.csv) preserve switch counts and calls
whose elapsed time exceeded 1.08 times thread time. All calls remain
in the analysis. This evidence locates a cost in the vector loop.
It cannot identify a specific CPU stall or guarantee the same savings
for other input types.

## Acceptance

The table shows **candidate misses / same-binary control misses**.
Each full comparison has 2,214 pairs and each internal comparison has
1,224. Focused trials have 24 pairs covering just the four operations.
Every original whole-suite report returned 1.

| Raw archive | Full | Internal Imgproc | Focused |
| --- | ---: | ---: | ---: |
| [M5 dispatch](apple-m5-dispatch.zip) | 429 / 293 | 174 / 191 | 0 / 7 |
| [M5 depth](apple-m5-depth.zip) | 66 / 185 | 90 / 130 | 0 / 6 |
| [EPYC dispatch](epyc-9334-dispatch.zip) | 99 / 45 | 59 / 19 | 0 / 0 |
| [EPYC depth](epyc-9334-depth.zip) | 90 / 74 | 48 / 32 | 1 / 0 |

On M5, dispatch alone missed on Add in round 6 at 1.178×. On EPYC
with depth, Square, Product and Weighted missed in round 1 at 1.095×,
1.350× and 1.342×. Isolated Add missed in round 3 at 1.158×. A fresh
six-round EPYC full run on the same depth binaries recorded zero target
misses but still had 91 candidate and 39 control misses overall.
Keep both full results. No proof attributes those target misses to load.

The internal driver covers Weighted at three resolutions with alpha
0.125. It showed no candidate misses on those cases on either host.
The depth savings were 42.6–45.3% on M5 and 6.7–9.5% on EPYC. The
driver hardcodes `scalar_baseline` on these rows. It cannot establish
the executed route. The full driver uses alpha 0.1 and reported
`opencv_ui` with observed ISA unknown for all four operations.

### Collateral checks

M5 Canny at 1920×1080 missed 6/6 with depth, median 1.102×.
The isolated run missed 1/6 with median 0.984×. That run changed both
the surrounding workload and the link. The difference alone cannot
identify a placement effect. See the [six-pair contrasts](canny.csv)
and the isolated [M5](apple-m5-canny.zip) and [EPYC](epyc-9334-canny.zip)
measurements.

In EPYC internal runs the 640×480 F32 C4 nearest and exact nearest
Resize paths missed 6/6, with ratios of 1.219× and 1.231×. The
[layout replay](epyc-9334-layout.zip) relinked unchanged objects with
0, 16, 32 and 64 bytes of padding. Each path missed 6, 0, 0 and 0 times
respectively. Both met the layout-sensitivity test. Whole-image movement
alone cannot confirm the cause for a specific function. Keep these
misses pending the [matched-address checks](../../../readme.md#确认布局干扰后的验收).

The four layouts recorded 209/4,896 misses, including 4/72 for Weighted.
Twenty-five cases were sensitive to layout. None met the persistent
operator-loss criterion. The original 48 candidate and 32 control
misses remain in the joint report.

## Reproduction

1. Start at `2e3ab5d` and copy the [updated test file](../../../../test/imgproc/arithmetic/accumulate_test.cpp)
   from this report's revision before building tests. Check its `case_source`
   digest in the manifest. The archived baseline binaries from `1545fef`
   have the same product and benchmark inputs. Verify the hashes in
   the [manifest](accumulate.meta.json) and apply `candidate.diff`
   from the selected archive to a separate source copy. Build with the
   [same Release settings](../2026-12-26-p11-f32-swap/README.md#measurement-and-replay)
   and OpenCV `d48bf69`. Both variants passed 238 Imgproc tests and 48
   OpenCV contract tests per host. Run the three [Accumulate tests](../../../../test/imgproc/arithmetic/accumulate_test.cpp)
   again with optimization disabled. The new test checks U8 and F32,
   one, three and four channels, masking, forced dispatch, strided
   source and destination rows, exact arithmetic and ROI borders.
2. Run the [paired collector](../../../readme.md#超限原因复核) sequentially
   with one thread. Use the system scheduler on M5 and CPU 24 on EPYC.
   Unpack one archive into an empty directory and replay `full` and
   `internal` with `--runs`. Use `--driver full` for `recheck` in the EPYC
   depth archive. Verify the JSON hashes. All 204 supported internal
   cases must match the original checksums. The full driver has 369
   valid rows and one unsupported row. It does not export checksums.
3. For `focused` use the [isolation patch](../2026-12-26-p11-f32-swap-isolation/apple-m5/focus.zip)
   on the three cvh full comparison translation units. Use `CVH_FOCUS`
   with each of the four names in the manifest. Each isolated run records
   its output hash after timing. These matched across hosts and both
   experiments. The Canny archives have a separate patch and use the
   internal driver with `CVH_FOCUS=CANNY`.
4. For the [M5 trace](m5-calls.zip), apply `call.diff` from the
   [original probe archive](../2026-12-26-p11-call-checks/m5-calls.zip)
   to scratch copies of Phase 1, relink and set `CVH_CALL_TRACE=1`.
   Follow the recorded order of 24 processes. The two B executables
   alternate their order within the B slot of each A/B/C permutation.
   They share the same A and C controls. Recompute medians from indices
   2–51 and the driver time from the fastest block of ten calls.
5. For the EPYC layout check, unpack the depth and layout archives
   into one empty directory. Run `benchmark/internal/attribution.py`
   with `--driver internal --runs internal --layout raw` from that
   directory, using the absolute script path and a new `--output`.
   Compare the output hash to `joint_sha256`. Expect exit 1.
