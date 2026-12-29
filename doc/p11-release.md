# P11 · cvh v0.1 release record

[The first release](https://github.com/zihaomu/cvh/releases/tag/v0.1) uses
Git tag `v0.1`. The CMake package and
`VERSION.txt` use the three-component spelling `0.1.0`.
The measured headers are from [7106b4d](https://github.com/zihaomu/cvh/commit/7106b4d99eb2831b8705293f7aebc7b2aab490f7).
See the [current measurements](#v01-measurements) and
[publication decision](#p116-publication-decision). Subsequent changes for
v0.1 cover documentation and measurement records only.

The product surface is frozen at [26df35c](https://github.com/zihaomu/cvh/commit/26df35cc98f0d3fb83cbe954743381f668e15a62).
The [API inventory](opencv-core-imgproc-api-coverage.md) covers 123 supported
operation families. Bayer demosaicing remains a preview. The ONNX example
is optional. Keep the product headers, build settings and benchmark inputs
fixed during measurement. Revalidate any change to those inputs.

| Step | Status | Exit criteria |
| --- | --- | --- |
| P11.1 · Scope | Complete | Consolidate docs, freeze API, pass the documentation checks. |
| P11.2 · Full comparison | Complete · 7106b4d | Three single-thread Release Auto runs on M5 and EPYC, matching metadata, raw data, reports and README. |
| P11.3 · Regression review | Complete · timing gates open | Check internal regressions, the 76 retained Core cases and PF1–PF6 in both cache modes. Keep failed gates visible. |
| P11.4 · Distribution | [Verification record](https://github.com/zihaomu/cvh/releases/tag/v0.1) | Verify platform CI, sanitizers, upstream comparisons and external consumers of the source archive. |
| P11.5 · Release materials | [Notes and assets](https://github.com/zihaomu/cvh/releases/tag/v0.1) | Supply release notes, changelog, contribution and security guidance, a versioned archive and an independently verified checksum. |
| P11.6 · Publication | [Approved for v0.1](#p116-publication-decision) | Publish the verified commit with its exact archive, checksum and open timing checks. |

Use the [release checks](ci.md#7-release-checks) and the
[Pipeline measurement rules](pipeline-performance-proof-plan.md).
Performance thresholds and numerical tolerances stay fixed. Record the exact
revision for each run and check for changes between that revision and any
release artifact. A passing operator comparison alone cannot authorize release.

## P11.2 measurements

### v0.1 measurements

The [December 29 comparison](../benchmark/opencv_compare/results/README.md#current-snapshot)
includes the [P12.5 include changes](p12-adoption.md#include-changes) and
the [P12.9 expression change](p12-adoption.md#pr-38-merge-decision-and-follow-up).
Each host ran three single-threaded Release sessions. All
[580 inputs](../benchmark/opencv_compare/results/2026-12-29-product-auto/compare-inputs.sha256)
matched before and after measurement. Across 369 comparable cases the
geometric mean of OpenCV time divided by cvh time was 1.0237× on M5
and 0.8197× on EPYC. The unsupported BGR-to-NV12 reference stays visible.

The three [retained Core runs](../benchmark/opencv_compare/results/2026-12-29-product-auto/retained/stability.en.md)
kept the checksums and observed NEON paths for all 76 cases. Latency
spread exceeded 5% in 46 cases on the shared M5. The isolated ARM64
stability check remains open.

On each host, 144 Pipeline results matched the scalar oracle. All 36
fused Auto runs used a single execution group with zero workspace,
full-frame intermediates and per-run allocations. The archived metadata
fills in the verified revision, CPU and OpenCV build where the benchmark
used placeholders. Both aggregate CSVs reproduced byte for byte on replay.

| Host and observed ISA | Hot | Streaming | CV over 3% | Passing combinations |
| --- | ---: | ---: | ---: | ---: |
| [M5 · NEON](../benchmark/results/opencv/pipeline/stable/2026-12-29-v01/apple-m5/proof.en.md) | 1.399× | 1.341× | 65/144 | 0/12 |
| [EPYC · AVX2](../benchmark/results/opencv/pipeline/stable/2026-12-29-v01/epyc-9334/proof.en.md) | 0.876× | 0.883× | 41/144 | 0/12 |

Ratios above one favor cvh. For the EPYC linear resize cases PF1, PF2
and PF4, hot-cache ratios were 0.446×, 0.499× and 0.495×. M5 PF5 reached
3.493× hot but missed the stability requirement. Avoid a general speed
claim for these recipes. The [timing criteria](pipeline-performance-proof-plan.md)
and [performance priorities](#performance-priorities) remain separate.

The [six-pair regression review](../benchmark/opencv_compare/results/2026-12-29-v01-checks/follow-up.en.md)
recorded 599/5,520 M5 and 419/5,520 EPYC comparisons over 8%. One M5 case
and 46 EPYC cases missed all six pairs. Same-binary controls had 318/2,760
and 74/2,760 misses respectively. All output checksums matched. Keep the
original failures visible when reviewing application impact.

### Post-merge checks

The [December 27 runs](../benchmark/opencv_compare/results/README.md#historical-snapshots)
use 7345410 after the F32 integration. OpenCV time divided by cvh time
averaged 1.0317× geometrically on M5 and 0.8258× on EPYC. The 578 inputs
matched before and after collection. Every run had 369 comparable cases
and one unsupported reference. The 76 [retained Core cases](../benchmark/opencv_compare/results/2026-12-27-product-auto/retained/stability.en.md)
kept their checksums and NEON paths. On the shared M5, 35 still exceeded
5% spread. The isolated ARM64 stability requirement remains open.

The [six-pair internal rerun](../benchmark/opencv_compare/results/2026-12-27-p11-postmerge/README.md)
compares the integrated revision with pre-P10. M5 had 974 misses in
5,520 comparisons, EPYC 368 in 5,520. Every checksum matched.
One M5 case and 41 EPYC cases missed in all six pairs. F32 BGR-to-RGB
passed each time. The per-pair 8% gate remains open.

Three new sessions per host used the [same settings](#pipeline-results).
Every one of the 144 rows per host passed the scalar oracle. All 36
fused Auto executions per host retained zero workspace, intermediate
frames and allocations. No timing exception applies.

| Source | Hot | Streaming | CV over 3% | Passing combinations |
| --- | ---: | ---: | ---: | ---: |
| [Apple M5](../benchmark/results/opencv/pipeline/stable/2026-12-27-p11/apple-m5/proof.en.md) | 1.415× | 1.318× | 93/144 | 0/12 |
| [EPYC 9334](../benchmark/results/opencv/pipeline/stable/2026-12-27-p11/epyc-9334/proof.en.md) | 0.891× | 0.884× | 36/144 | 0/12 |

The archived Pipeline metadata supplies the verified revision, OpenCV
paths and host label for fields the executable left at their defaults.
The aggregate CSVs reproduced the originals byte for byte on replay.
The older P11.3 tables below describe earlier builds.

### Initial comparison

The [six full runs](../benchmark/opencv_compare/results/README.md#historical-snapshots)
used cvh `5313fc2` and OpenCV `d48bf69`. Each host recorded 369 valid cases and
one unsupported BGR-to-NV12 reference. The geometric mean of OpenCV time
divided by cvh time was 1.0201× on M5 and 0.8175× on EPYC 9334.
The switch from Xeon to EPYC prevents a direct Linux regression comparison.

## P11.3 follow-up

| Work | State | Decision criteria |
| --- | --- | --- |
| A · Measurement and replay | Mechanism verified · timing still blocked | Keep every 8% breach, reject invalid input, separate isolated and repeated misses and validate output checksums. |
| B · Repeated regressions | Rechecked · no product change accepted | Use identical inputs and alternating pairs to recheck the EPYC color, threshold and pyramid cases. Test in-place RGB swaps, tails and ROI. Reject collateral regressions. |
| C · GCC layout | Complete · no compiler flag change | Relink identical objects, verify actual addresses and quantify timing changes without editing the kernels. Compare pre-P10 with the current headers independently. Preserve the 8% gate. |
| D · Independent retest | Complete · neither edit accepted | Recheck the two-pixel F32 swap and the standalone shorter pyramid loop over all layouts with the same cases, checksums and dispatch. |
| E · F32 BGR ↔ RGB | Integrated in P · release gate open | Verify AVX2 and Universal Intrinsics with scalar fallback, unaligned and in-place ROI, tails and OpenCV. Compare default Release builds on EPYC and M5. Retain the 8% limit. |
| F · Isolate timing misses | Complete · timing blocked | Recheck all cases with prior misses on the original binaries. Time cases with three or more misses separately. Verify inputs, routes and checksums and keep the 8% paired gate unchanged. |
| G · Timing attribution | Verified · timing blocked | Separate persistent candidate losses, layout sensitivity and same-binary variation. Validate paired evidence and retain every 8% breach. |
| H · M5 Bayer and accumulate | Complete · spikes unresolved | Hold Release binaries and inputs fixed across preceding workload, cache pressure and buffer reuse controls. Verify output hashes, routes and repeated paired results. |
| I · M5 per-call timing | Complete · timing blocked | Compare monotonic wall time with calling-thread CPU time for Bayer and Accumulate. Check timing overhead, scheduling signals, hashes and dispatch without replacing original gate data. |
| J · EPYC sparse connected components | Complete · placement effect reproduced | Repeat the original 320×240 SPARSE_8 case, isolate it, verify symbol placement, validate all checksums and preserve the 8% limit. |
| K · M5 Accumulate cycles | Complete · operation dispatch implicated | Isolate changes in CPU cycles with fixed input, counters and controls. Verify outputs and distinguish evidence for the hot loop from claims about hardware. |
| L · Review of confirmed layout effects | Complete · no waiver | Specify reproducible checks for matched placement, reversal and controls. Exercise the EPYC case and invalid evidence while retaining the original 8% verdict. |
| M · C++ Accumulate dispatch | Complete · both patches withdrawn | Move operation selection outside the vector loop without duplicating kernels. Verify the four operations, scalar fallback, masks, tails and ROI. Check generated code and run six paired Release rounds on M5 and EPYC. Preserve the 8% gate and withdraw a failed candidate. |
| N · Merge review for layout effects | Complete · no exception granted | Test an explicit decision for confirmed collateral placement effects against the F32 swap and Accumulate archives. Preserve every 8% comparison, reject incomplete evidence and keep publication separate. |
| O · Standalone timing tools | Merged · `e312dab` | Replay archived measurements without product or test inventory changes. Verify the tool suite, independent review and CI. |
| P · F32 integration | Merged · `a287879` | Separate noise from recurring collateral losses. Review the exact product diff, retained evidence, risks and CI independently. |
| Q · Accumulate candidate | Complete · #29 blocked | Check the four EPYC Weighted misses against original binaries and controls. Keep the measured patch separate for review. |
| R · Post-merge readiness | Review complete · release blocked | Rebuild and measure the integrated headers on M5 and EPYC, verify Core stability, rerun the six Pipeline recipes and validate the package externally. Keep unresolved gates visible. |

Keep the pre-P10 and frozen comparisons distinct. Use a same-binary control
to characterize measurement scatter. Neither a noisy control nor a favorable
median overrides the per-pair limit.

The [GCC layout control](../benchmark/readme.md#gcc-链接布局对照) reuses
unchanged objects and checks the actual offsets of linked symbols.
All six zero-padding binaries matched the digests from the earlier
two-pixel and pyramid experiments. Each build covered four entry positions
modulo 64. Keep individual failures even when a case changes direction.
[Forcing 64-byte alignment](../benchmark/opencv_compare/results/2026-12-25-p11-layout/README.md#candidate-retest)
kept the target gains but introduced a 25.2% sparse connected-components
slowdown in six of six F32 pairs. Keep the existing compiler and linker
settings. Both candidates still have misses under the original gate.

The [four-layout historical control](../benchmark/opencv_compare/results/2026-12-25-p11-layout/README.md#historical-control)
recorded 370 misses in 4,896 internal comparisons. Five cases exceeded
8% in all 24 pairs. At 640×480, F32 BGR-to-RGB and the three-level U8
pyramid cost 79.8% and 13.6% more across the four layouts. The unchanged
U8 C1 threshold missed six times on the original link and only once in
18 pairs on the others. Investigate the color and pyramid paths first.

The [paired runner](../benchmark/readme.md#配对验收) alternates order and
compiles both revisions with the same harness. Stable comparisons require
the frozen inventory. A zero median, reused sample, inconsistent route
within one revision or changed checksum invalidates the evidence. The
[retained check](../benchmark/opencv_compare/README.md) compares post-timing
output checksums and observed NEON paths across three runs. The historical
replay below preserves every valid breach and both invalid M5 medians.
The full Auto CSV and metadata replay byte for byte on both hosts.

[PR #23](https://github.com/zihaomu/cvh/pull/23) introduced these checks.
It merged as `1ef94ba` after [all six jobs](https://github.com/zihaomu/cvh/actions/runs/51719779633)
passed, including a retry after macOS runner capacity was exhausted.
A live quick run against `b909b5c` reported Core misses and still finished
all 67 Imgproc comparisons before returning 1. The [same-binary controls](../benchmark/opencv_compare/results/2026-12-25-p11-gates/README.md)
flagged 384/2,148 M5 Core, 61/2,148 EPYC Core and 71/612 M5 Imgproc
comparisons. The M5 [retained runs](../benchmark/opencv_compare/results/2026-12-25-p11-gates/apple-m5/retained/stability.en.md)
matched all 76 per-case checksums and NEON paths. Sixty-six cases exceeded
5% spread on the shared host. The isolated ARM64 check remains open.

The new F32 red/blue [regression test](../test/imgproc/internal/cvtcolor_dispatch_test.cpp)
checks both directions in place on an offset 37-pixel ROI. It compares the
entire parent buffer in scalar and Auto modes. With the frozen product
headers, all 69 color tests and all 236 Imgproc tests passed on M5.
The [first Linux inventory check](https://github.com/zihaomu/cvh/actions/runs/51726115917/job/159904040952)
ran 236 with zero failures and skips but still expected 235. The ARM64 and
x86-64 inventories now require the additional test.
The first follow-up grouped four pixels on GCC x86-64. Both nearest-neighbor
resize modes exceeded 8% in every EPYC pair, so this edit stays out of the
product. The [three-version EPYC recheck](../benchmark/opencv_compare/results/2026-12-25-p11-gates/README.md#epyc-recheck-against-pre-p10)
confirmed both resize misses. The current product still trailed pre-P10 on
all 12 original cases in at least five of six pairs. Both the original and new builds placed F32
BGR-to-RGB first by slowdown ratio. The new median was 1.8003 times
pre-P10 latency. U8 threshold ratios ranged from 1.4503 to 1.4951 and
U8 C1 pyramid ratios from 1.1456 to 1.1622. The updated timer recorded
positive medians for every new convexity measurement.

[Five follow-up experiments](../benchmark/opencv_compare/results/2026-12-25-p11-gates/README.md#isolated-product-experiments)
kept output checksums and passed targeted tests, but each had other cases
over the limit in every pair on at least one host. All were rejected.
The [layout retest](../benchmark/opencv_compare/results/2026-12-25-p11-layout/README.md#candidate-retest)
confirmed gains on EPYC. At 640×480, two-pixel F32 BGR-to-RGB took
40.1% less time internally and 37.3% less in the full driver. The
shorter three-level pyramid loop saved 23.6% and 17.2% respectively.

Keep both patches outside the headers. On the full odd-size copy,
both edits missed 24/24. The [independent controls](../benchmark/opencv_compare/results/2026-12-25-p11-layout/README.md#odd-size-copy-and-decision)
did not reproduce that pattern even on the original binaries.
The pyramid target missed twice in the additional six original-link
pairs. Recheck F32 first on a quiet host with the same-binary control,
then pyramid separately. Require the unchanged gate and M5 checks.
The layout tool merged in [PR #25](https://github.com/zihaomu/cvh/pull/25)
after [all six jobs passed](https://github.com/zihaomu/cvh/actions/runs/51744501285).

### F32 swap candidate

Sections E through N describe the [experimental branch at f5612bb](https://github.com/zihaomu/cvh/tree/f5612bb46a93b3b3053cbe152bc5f8f6ef21f7f8). Use that revision for the
candidate headers, tests and relative links in the dated studies.
The standalone tooling change leaves the main product and test inventory intact.

The [three-channel path](../include/cvh/imgproc/detail/cvtcolor_rgb_gray.hpp)
uses the existing AVX2 runtime check for groups of eight pixels. Each
group reads all 24 floats before any store. The 128-bit Universal
Intrinsics path handles four pixels at a time when selected. Smaller
inputs and tails use the existing scalar loop. The public API, default
compiler flags, U8 thresholds and four-channel conversions stay unchanged.

The [dispatch tests](../test/imgproc/internal/cvtcolor_dispatch_test.cpp)
exercise forced modes, strided source and destination views, in-place
round trips and tails. Both M5 and EPYC passed the focused tests with
optimization on and off. The [upstream check](../test/opencv_contract/opencv_contract_smoke_test.cpp)
compares the in-place ROI against OpenCV at nine widths. It passed on
both machines. EPYC passed all 48 contract tests in Release. Its 10 color
dispatch tests also passed with ASan and UBSan. Both platforms ran all 237 Imgproc
tests without failures or skips. M5 also passed the module and upstream
checks with optimization off.

The [paired F32 results](../benchmark/opencv_compare/results/2026-12-26-p11-f32-swap/README.md) show
60.7% less full-driver latency on EPYC and 23.4% less on M5 at 640×480.
The target improved in every pair. The internal suite still had 49/1,224
misses on EPYC and 114/1,224 on M5. The candidate remained on its own branch
pending the later integration review. No public comparison or tag changes.

### Independent checks of other operators

[PR #27](https://github.com/zihaomu/cvh/pull/27) passed [six CI jobs](https://github.com/zihaomu/cvh/actions/runs/51892098057)
at `bd14b60`. The [independent study](../benchmark/opencv_compare/results/2026-12-26-p11-f32-swap-isolation/README.md)
retested all 259 previously affected host and driver cases, then ran the
16 most frequent cases separately on both hosts. Original binaries still
failed the internal timing check with 36/1,224 misses on EPYC and
121/1,224 on M5. The F32 swap improved in all 24 additional pairs.

On EPYC, moving only the box mean function reproduced about 30 µs of
adaptive-threshold latency in either build. At matched positions all
24 candidate comparisons stayed within 8%. The original cross-version
GCC layout replay rejected the F32 dispatch change and remains invalid.
The PR stayed in draft for further review. The M5 experiments below check whether the
preceding workload and buffer reuse explain the full-driver results.

### Timing attribution

The [attribution runner](../benchmark/readme.md#超限原因复核) replays all
four original comparisons with their original failure counts. On M5,
22 candidate misses coincided with the broad same-binary slowdown in
internal round five. New measurements also record process CPU time and
involuntary context switches. Keep process-level evidence separate from
claims about a specific operator.

For EPYC full, anchor each layout to its own serial executable and route.
All 301 misses in 8,856 layout pairs remain visible. Of 369 cases, 26
showed sensitivity to placement and none met the criteria for a persistent
operator loss. Adaptive threshold missed six times in serial measurements
and 6, 1, 0 and 0 times across the four layouts. The standalone layout
check still rejects a dispatch change. No diagnostic overrides the 8% gate.

### M5 Bayer and Accumulate

[Fresh measurements and controls](../benchmark/opencv_compare/results/2026-12-26-p11-attribution/README.md)
kept the internal EPYC gate blocked with 22/1,224 candidate misses
and 35/1,224 same-binary misses. The 320×240 sparse connected components
case missed 5/6 times. See the independent retest below.

On the original M5 binaries, Bayer missed 6/12 and Accumulate 7/12
over two full series. Each also missed 4/12 in the same-binary control.
Writing the preceding output to the target address instead of another
buffer gave paired medians of 0.9996× and 0.9985×. With cache pressure,
pre-touch and rotating buffers, pooled contrasts stayed within 4% of
parity. All 612 instrumented measurements preserved target hashes.

Accumulate still had two 1.96× spikes. The OpenCV reference also
slowed by more than 8% in six of the seven Accumulate misses. Check per-call scheduling
and CPU time on a quiet M5 before changing either kernel. Preserve the
8% gate, the existing product code and the original review record for PR #27.

### Per-call scheduling on M5

The [per-call study](../benchmark/opencv_compare/results/2026-12-26-p11-call-checks/m5.md) recorded 9,000 measured calls.
Only 60 had elapsed time above 1.08× calling-thread CPU time. All 27
misses in 120 traced B/A and C/A comparisons persisted when checked
against CPU time, including all eight Accumulate and two Bayer candidate
misses. In the slow Accumulate pairs the cycle count rose by
roughly 27–76% with almost unchanged instruction totals. A change to alignment
did not have a consistent effect in the baseline controls. Keep the
earlier failures and avoid changing the product based on these traces.

For the M5 data, `switches` in [cycle groups](../benchmark/opencv_compare/results/2026-12-26-p11-call-checks/m5-bands.csv)
counts calls with an involuntary switch. In [transitions](../benchmark/opencv_compare/results/2026-12-26-p11-call-checks/m5-transitions.csv)
it counts all recorded voluntary and involuntary switches.

### EPYC sparse connected components

The [independent study](../benchmark/opencv_compare/results/2026-12-26-p11-call-checks/epyc.md) repeated 5/6 misses
at 320×240 on the original binaries, with median B/A 1.089×.
Four whole-suite layouts gave 5, 2, 0 and 0 misses. With only the
isolated kernel moved to the suite's offsets modulo 4,096 the ratio
was 1.087×. Reversing those positions gave 0.912×. When both revisions
used the same link address there were no misses in 24 comparisons.
Keep the kernel and compiler defaults unchanged. The suite still
failed with 48/1,224 candidate misses and 41/1,224 control misses.

### M5 Accumulate cycles

The [two inner-loop experiments](../benchmark/opencv_compare/results/2026-12-26-p11-accumulate/README.md)
retained the output hashes across 144 traced processes. Replacing the
input-depth load and conditional jump left both fast and slow calls.
Placing the U8 add directly after the loads reduced calls at or above
300,000 cycles from 429/900 to 1/900. Median paired cycles fell 20.4%.
Three of 18 elapsed-time comparisons against stock still exceeded 8%.
This identifies operation dispatch as a useful target for a portable
experiment. No assembly changes enter the product or release gate.

### Review of confirmed layout effects

The [placement review](../benchmark/readme.md#确认布局干扰后的验收)
replayed all 90 isolated measurements against the archived EPYC suite
and four linked layouts. Matching addresses removed the positive misses.
Both builds slowed down at the same position and the cross-build ratio
reversed when the positions were exchanged. Stop optimizing the sparse
kernel on this evidence. The original report, including 183 layout
misses and exit code 1, remains intact. Require a fresh default-build
gate for any proposed fix.

### Portable Accumulate dispatch

[Two C++ trials](../benchmark/opencv_compare/results/2026-12-26-p11-accumulate-dispatch/README.md) specialized the shared loop
by operation. The second also read the input depth once before the loop.
M5 full comparisons improved 40.6–52.0% across all four operations.
On EPYC the corresponding gains ranged from 0.8% to 24.5%. The same
EPYC binaries missed three target pairs in the first full series and
none in a repeat. A separate focused run still missed once on Add.

The second patch failed internal acceptance with 90/1,224 misses on M5
and 48/1,224 on EPYC. Two EPYC Resize cases changed from 6/6 to 0/6
misses when relinked. The layout evidence remains diagnostic. Neither
patch enters the product. Retain the new ROI and dispatch tests and the
exact trial patches in the evidence archives.

### Merge review for layout effects

The [decision procedure](../benchmark/readme.md#性能优化的合入裁决)
replays two independent six-round series, checks declared targets at
all covered sizes and preserves every 8% failure. The original strict
report is retained below. The subsequent integration review records
controls, residual risk and a separate decision. No release exception applies.

The [two-host review](../benchmark/opencv_compare/results/2026-12-27-p11-merge-review/README.md)
found 0/24 default F32 swap misses across M5 and EPYC. Both hosts
require further review. The EPYC sparse kernel missed 5/6 again
and the observed loss exceeded the restored effect. Weighted had
0/72 default misses across three sizes but 4/72 EPYC layout misses
on the target itself. M5 also showed large same-binary variation.
At that stage PR #27 stayed in draft and both Accumulate patches were withdrawn.

### Integration status

[PR #28](https://github.com/zihaomu/cvh/pull/28) merged after
[all six CI checks](https://github.com/zihaomu/cvh/actions/runs/52082097255)
passed. The main product tree was unchanged. [PR #27](https://github.com/zihaomu/cvh/pull/27)
then merged after [all six CI checks](https://github.com/zihaomu/cvh/actions/runs/52083212575)
and the [ARM64 classifier](https://github.com/zihaomu/cvh/actions/runs/52083212446)
passed. Its merge tree matches the independently reviewed head `85d81b1`.
The original 8% failures and release hold remain in effect. The
[Accumulate proposal](https://github.com/zihaomu/cvh/pull/29) is separate.

### Standalone timing tools

Keep the linked studies as replay fixtures. The attribution and review
commands and their tests run against the archived executables' measurements.
They do not require either proposed optimization in the build. Verify the
full comparison inventory, checksums, route notes and all historical
exit codes. The two product decisions remain independent of this change.
Only independent review and a green CI run authorize the tooling merge.

### EPYC Accumulate controls

[Four repeat series](../benchmark/opencv_compare/results/2026-12-27-p11-accumulate-controls/README.md)
used the original 16- and 64-byte links. Weighted missed twice in
36 forward comparisons, once at the same position and size as before.
Both failures also exceeded the second baseline. Reverse comparisons
had no target misses. With a companion on the sibling CPU, focused
candidate latency reached 1.918–1.979 times the solo value. A second
core had much less effect. The initial timing records cannot establish
whether the sibling was active during the four original misses.
Keep #29 in draft. No Accumulate header change is part of this decision.

### F32 integration review

The [case register and reverse controls](../benchmark/opencv_compare/results/2026-12-27-p11-f32-review/README.md)
cover both stable suites, the full driver and the four EPYC links.
The swap has 0/48 earlier stable misses and 0/24 EPYC layout misses.
One M5 full-driver miss coincided with a slowdown in all 16 neighboring
supported cases for both libraries. It did not repeat after reversing
the control roles. The EPYC default build still costs roughly 9 µs on
sparse connected components and 523 µs on 1080p U8 C1 pyrUp.

Keep these measured costs visible in the independent integration review.
The [product change](https://github.com/zihaomu/cvh/pull/27) restores
the F32-only test inventory of `bd92e58`. Both local optimization modes
passed 237 Imgproc and 48 differential tests. The extra Accumulate ROI
test belongs with its own candidate. Keep the strict timing report and
release hold in force regardless of the merge decision.

### Integration decision · December 27

Independent review approved the [tools at 126e2c2](https://github.com/zihaomu/cvh/pull/28)
and the separate [F32 product diff through 793bd47](https://github.com/zihaomu/cvh/pull/27),
subject to passing CI in that order. The delegated review covered
15 measured series, 408 stable and 738 full comparisons by case, the
reverse controls and all eight normalized pyrUp disassemblies.
It accepts the EPYC sparse and pyrUp costs above for this change only.
The Imgproc maintainer should reopen or revert for a repeat target
loss, a correctness or dispatch mismatch, or sustained algorithm loss
at matched positions. The strict machine verdict remains `retest`.

Reading note for the dated F32 review, the EPYC 1080p buildPyramid
ratio in J was [1.118488×](../benchmark/opencv_compare/results/2026-12-27-p11-f32-review/review.csv).
At three decimals it rounds to 1.118×. The prose rounded this up by
0.001. No comparison, digest or decision changes.

## P11.3 report validation

The Pipeline report now uses the supplied device label and reports timing
decisions from the input rows. The previous template always named Apple M5
and described PF1–PF6 using an earlier experiment. Replaying the August M5
LUT-consumed sessions and the December M5 sessions produced byte-identical
aggregate CSVs before and after the wording change. The timing thresholds
and validation rules are unchanged.

### Paired regressions

The [six-pair replay](../benchmark/opencv_compare/results/2026-12-25-p11-regressions/README.md)
returned 1 on both hosts. M5 had 574 misses in 5,518 valid comparisons
and two invalid zero timings. EPYC had 297 misses in 5,520 comparisons.
Both kept all internal checksums. The M5 retained Core check still had
40 of 76 rows above the spread limit in a second run set. The highest
priority EPYC regression at that point was the F32 three-channel red/blue swap.
The independent retest above separates it from the threshold findings.

### Rejected F32 reorder experiments

Two isolated edits to `reorder_three` kept the same API and reference.
The [paired rows](../benchmark/opencv_compare/results/2026-12-25-p11-reorder.csv) and
[metadata with both patches](../benchmark/opencv_compare/results/2026-12-25-p11-reorder.meta.json)
record the full-profile sampling settings and binary digests. A is the
P11 baseline and B is an experimental header. Each value below is the
median of three paired B/A latency ratios for 640×480 F32 BGR-to-RGB.
A value below 1 favors the edit.

| Experiment | Apple M5 | EPYC 9334 | Decision |
| --- | ---: | ---: | --- |
| Constant red/blue offsets for three-channel output | 0.774×, repeat 0.776× | 0.935× | Reject. The EPYC slowdown against pre-P10 persisted and ten other cases exceeded 1.08 in all three pairs. |
| Same offsets with a four-pixel F32 loop | 1.293× | 0.568× | Reject. M5 regressed in every pair. On EPYC both axis-1 extrema, checkRange and masked threshold regressed in every pair. Their median slowdowns were 22–25%. |

The two additional M5 misses for the first edit, half-size resize and
packed GEMM, did not repeat consistently in its second set. Both edits
passed the local color dispatch tests and an in-place, strided F32 ROI
round trip with optimization enabled and disabled. Neither edit entered
the product. Check the compiler output and repeat the other affected
cases before considering a replacement.

### Pipeline results

All 144 implementation rows on each host passed the scalar oracle.
The 36 fused Auto runs per host satisfied the one-group and zero workspace,
intermediate frame and allocation checks. The time ratios below divide
OpenCV latency by fused Auto latency. The family and individual timing
gates remain open. For example, PF3 hot measured 0.618× at the median
on M5 and PF1 hot measured 0.444× on EPYC.

| Host and raw sessions | Observed Auto ISA | Hot | Streaming | CV over 3% | Passing combinations |
| --- | --- | ---: | ---: | ---: | ---: |
| [Apple M5](../benchmark/results/opencv/pipeline/stable/2026-12-25-p11/apple-m5/proof.en.md) | NEON | 1.425× | 1.312× | 105/144 | 0/12 |
| [AMD EPYC 9334](../benchmark/results/opencv/pipeline/stable/2026-12-25-p11/epyc-9334/proof.en.md) | AVX2 | 0.952× | 0.886× | 43/144 | 0/12 |

Both hosts used the [same sources and platform settings](../benchmark/opencv_compare/results/README.md#builds-and-reproduction)
as the full comparison. For each session number from 1 to 3, run
`cvh_benchmark_pipeline_compare` with `--profile stable --cache-mode both
--threads 1 --warmup 20 --iters 50 --repeats 15 --session N --ring-mib 64
--output pipeline-N.csv`. Replay the three CSVs with
[report_pipeline_proof.py](../scripts/report_pipeline_proof.py) in a fresh
directory using `--label`, `--output-csv` and `--output-md`. Preserve the
adjacent metadata. Both aggregate CSVs matched the original runs byte for byte.

## P11.4 distribution checks

### v0.1 package verification

The tested product at `7106b4d` passed [all six CI jobs](https://github.com/zihaomu/cvh/actions/runs/52485092000)
and [Linux ARM64](https://github.com/zihaomu/cvh/actions/runs/52485091994).
The archive at `f022ae9` matched all 1,432 Git entries, including executable
bits. Both hosts verified SHA-256
`bd093c8487e41343919414f4616e8d685d5ea893074106f63aff993875e436aa`
and the 580 measured inputs.

The installed package, direct scalar headers and FetchContent pinned to
the full commit each passed three tests on macOS arm64 and Linux x86-64.
Both hosts compiled the GUI preview. The initial path check compared
literal directory names and stopped on a symlink alias in FetchContent.
Resolving the actual header dependencies confirmed the intended paths,
optimization modes and absence of a dynamic cvh or OpenCV dependency.

This preflight precedes the Gaussian kernel label correction. See
[PR #39](https://github.com/zihaomu/cvh/pull/39) for the candidate
checksum, CI and consumer verification after the correction. Check the
exact source archive again if the release commit changes.

### External consumer retest

The unpublished archive of `6669a85` included the optional detector fix.
All 1,299 Git entries matched by content and executable bit. SHA-256
`c2768b7b3733ab769a927496f04e561c8a3d61f9f1a2d885a17f0e650a3a3591`
matched on both hosts. The subsequent `2f6cc09` changed the measurement
harness and documentation only. This is preflight evidence. Regenerate
the archive when a publication revision is selected.

On M5 and EPYC the installed, direct scalar and pinned FetchContent
configurations passed all 18 tests across the two hosts. The installed
preview compiled on both. Compiler dependency files resolved to the intended
headers for every executable under test. Both FetchContent builds used a
local Git mirror pinned to the archive commit. Neither `otool -L` nor
`ldd` showed a dynamic OpenCV or cvh dependency.

### Earlier preflight

Use the [source archive procedure](ci.md#verify-a-local-source-archive).
Run the examples outside the source tree with an installed package, direct
headers with optimization disabled and FetchContent pinned to a full Git
revision. Check header origins and runtime library dependencies. Validate
the final archive separately from the benchmark runs.

The [frozen product CI](https://github.com/zihaomu/cvh/actions/runs/51562685679)
passed all six jobs including upstream comparisons and sanitizers. Between
`26df35c` and the local preflight package `da58940`, only documentation,
benchmark results and the Pipeline reporting script changed.
[PR #21](https://github.com/zihaomu/cvh/pull/21) passed the
[six CI jobs](https://github.com/zihaomu/cvh/actions/runs/51704751029)
and [ARM64 classifier check](https://github.com/zihaomu/cvh/actions/runs/51704750986)
before merging as `1df1958`. Each later revision still requires its own CI.

| External consumers of `da58940` | Installed | Scalar direct | Scalar FetchContent | Display |
| --- | ---: | ---: | ---: | --- |
| macOS arm64 · Apple Clang 21 · CMake 4.3.2 | 3/3 | 3/3 | 3/3 | Compiled |
| Linux x86-64 · GCC 13.3 · CMake 4.4.2 | 3/3 | 3/3 | 3/3 | Compiled |

The installed and direct builds used the unpacked archive. FetchContent
used the same full commit via a local Git mirror on macOS and the public
remote on Linux. All three configurations ran `mat`, `image` and
`model_input`. The installed build also compiled `preview` without opening
a window. The commands used the intended include paths and both `otool -L`
and `ldd` found no cvh or OpenCV shared library dependency.

## P11.5 release materials

Review the [changelog](../CHANGELOG.md), [release notes](release-notes-0.1.0.md),
[contribution guide](../CONTRIBUTING.md) and
[private reporting instructions](../SECURITY.md). Use `v0.1` for Git and
`0.1.0` for the package version and archive filenames.

The unpublished source archive `cvh-0.1.0-da589402e258.tar.gz` came from
[da58940](https://github.com/zihaomu/cvh/commit/da589402e2586f650b62ac1a853346f031913b0e).
Its SHA-256 was
`03f793b98905a52c4a9d6df7c59ea56cd6067760aa3ec2414dfe658db2362edc`.
The Git archive commit, contents and executable bits matched all 865 files.
The 578 frozen inputs matched the [comparison manifest](../benchmark/opencv_compare/results/2026-12-25-product-auto/compare-inputs.sha256).
macOS `shasum`, a separate Python digest and Linux `sha256sum` agreed. A
later source revision needs a new archive and a new checksum.

## P11.6 publication decision

**On 2026-12-29 the maintainer approved a one-release exception for v0.1.**
The approval requires disclosing the following failures and verifying the
final commit in CI, its source archive and external consumers on both
hosts. The [release assets and verification record](https://github.com/zihaomu/cvh/releases/tag/v0.1)
identify the tagged revision, checksum and CI runs.

| Open check | Accepted risk for v0.1 |
| --- | --- |
| Internal latency | The 8% check failed. One M5 and 46 EPYC cases exceeded the limit in every pair. The largest repeated EPYC loss was about 1.08 ms for 1080p U8 C3 `inRange`. |
| ARM stability | On the shared M5, 46/76 cases exceeded 5% spread. Stability on an isolated ARM64 host is unverified. |
| Pipeline | Neither host passed all timing conditions for any of the 12 combinations. The x86 linear resize recipes remain a priority. No general speed advantage is claimed. |

This decision applies only to the measured v0.1 product. Preserve the
failed verdicts, 8% detection, numeric tolerances and all case inventories.
Future releases require their own review. Correctness, CI, package integrity
and cross-host consumer checks receive no exception.

The December 27 review held publication. The [earlier measurements](../benchmark/opencv_compare/results/2026-12-27-p11-postmerge/README.md#results)
remain available. A merge approval such as [#38](p12-adoption.md#pr-38-merge-decision-and-follow-up)
does not settle publication.

- Retain each 8% miss, the 5% ARM spread limit and the Pipeline latency
  and stability criteria. Report same-binary controls separately. Record
  the release decision and any accepted risks alongside the test results.
- Verify the final commit in CI, match the measured inputs, create a
  [source archive](ci.md#verify-a-local-source-archive) and verify its
  digest and consumers on macOS and Linux. Publish the same archive and
  checksum only after maintainer approval.

### Performance priorities

| Priority | Work | Evidence for the decision |
| --- | --- | --- |
| P0 | Release review | Count individual misses and cases affected in all six pairs. Show time per call and use independent controls to separate measurement variability from persistent changes. |
| P0 | x86 linear Pipeline | Compare PF1, PF2 and PF4 with OpenCV for both cache modes. Verify interpolation, tensor values, observed ISA and allocation counts. Keep PF5 and PF6 as nearest-neighbor controls. |
| P1 | `inRange` and `mixChannels` | Repeat 1080p U8 C3 matrix bounds and F32 channel routing in isolation. Check representative usage before changing either kernel. |
| P1 | `norm`, `normalize` and `reduce` | Check shared INF reduction and F32 row extrema. Distinguish changes in the reduction from scaling, caller code and placement. |

Keep other cases in the full suite and the [P12.9 follow-up](p12-adoption.md#pr-38-merge-decision-and-follow-up).
Select further optimization work by measured application impact.
