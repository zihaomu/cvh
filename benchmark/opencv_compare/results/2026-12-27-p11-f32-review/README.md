# F32 red and blue channel swap · integration review

[PR #27](https://github.com/zihaomu/cvh/pull/27) targets three-channel F32
BGR ↔ RGB, including in-place data. It leaves Accumulate unchanged.
The product headers match `1545fef`. The base headers match `13902c2`.
The product code, test sources and expected counts for this change match `bd92e58`.

**Recommendation.** Submit the swap for independent integration approval.
Retain the known costs on EPYC, including a measurable sparse labeling
loss. The evidence supports an address effect in that build. It does
not predict the result for every application linked against cvh.
The [strict diagnosis](../2026-12-27-p11-merge-review/README.md)
still reads `retest` on both hosts. All comparisons use the original
8% per-pair limit. No study or issue below is closed for publication.

## Target evidence

Each earlier series has six independent A/B/C triplets. A and C run
the original executable. B runs the candidate. Reported target
reductions are 1 minus the median of six B/A ratios.

| Host | Stable Imgproc target misses | Stable reduction across series | Full target misses | Full reduction across series |
| --- | ---: | ---: | ---: | ---: |
| Apple M5 | 0/18 | 21.3–22.3% | 1/24 | 19.4–26.8% |
| EPYC 9334 | 0/30 | 61.4–64.7% | 0/18 | 60.5–64.3% |

[All 15 series](targets.csv) include candidate and same-binary failures
across the whole suite. The EPYC stable target also passed 24/24
layout comparisons. The candidate selected AVX2 on EPYC and Universal
Intrinsics on M5. The full driver records the kernel route and ISA
separately. Stable records dispatch and notes, without an ISA field.

**The one target miss.** In M5 full H1 round five, the target cost
2.033× A and 2.106× C. OpenCV also cost 1.923× A. The eight supported
rows immediately before and after it [all slowed by over 90%](m5-window.csv)
for both libraries. The window excludes the unsupported NV12 reference.
The timing disturbance spans several operations. The data do not
identify its cause. The target miss did not recur in H2.

**Reverse control on M5.** We ran the exact same executables again,
now with the candidate in the two control slots and the original
binary in role B. [Reverse comparisons](reverse.csv) divide
each candidate time by the baseline in its own triplet. Each pair of ratios shares a baseline.
Each driver supplies six independent triplets. Neither copy missed on F32. The candidate
medians were 0.757× and 0.742× internally, 0.778× and 0.774× in full.
The [raw reports](m5-reverse.zip) also preserve the collector's
inverted ratios and return codes. No median was substituted for a miss.

## Risk on unchanged operations

The [stable case review](review.csv) includes all 408 host and case
combinations. M5 had 77 and EPYC had nine with at least one positive
B/A miss in both reviewed series. Only one case had a median above
1.08 in both series. All individual failures, including failures
outside this group, remain in the original evidence.

- **EPYC sparse ConnectedComponents, 320×240.** The five series
  recorded 4, 3, 5, 5 and 5 misses. In J and N the median cost
  increased by 8.2 and 8.9 µs. [Matching addresses](../2026-12-26-p11-call-checks/epyc.md)
  gave 0/24 misses, restoring the offsets gave 1.087× and reversing them
  gave 0.912×. N reached 1.097×, about one percentage point higher
  than the restored result. Its maximum was 1.120× against 1.115×.
  The J control miss and two misses at the 16-byte pad remain unresolved
  individually. The address experiment explains the direction and
  most of the recurring default loss. A downstream build can still pay it.
- **M5 sparse ConnectedComponents.** F and N both missed 3/6.
  Their B/A medians were 1.060× and 1.010×. Only one pair in each
  series exceeded both copies of the baseline. In the reversed
  stable run the corresponding medians were 0.939× and 0.912×.
- **EPYC U8 C1 pyrUp.** The default link repeatedly cost about 7.5%
  more. At 1080p the median paired increase was **523 µs** in the
  zero-padding layout. The 16 and 32 byte layouts were within 1% of
  parity. The 64 byte layout reversed the effect, saving 514 µs.
  The larger time follows entry offset 32 modulo 64 between builds.
  [All eight executables](symbols.csv) had the same 1,307 normalized
  instructions and 5,790 bytes in `upsample_kernel<uchar>`.
  [The precomputed kernel and public cases](pyr-up.csv) track each
  other. The small index setup alone cannot account for this cost.
  Moving the entire link also moves other functions. This is evidence
  of sensitivity, without single-function isolation for pyrUp.
- **Other EPYC cases.** At 1080p buildPyramid reached 1.119× in J
  and 1.005× in N. The first three series were close to parity.
  Some artificial pads slowed Canny, nearest resize and threshold
  repeatedly. These losses did not persist across the original links.
  A different consumer link can expose them.

[Full comparisons](full.csv) lack per-case checksums and remain
diagnostic. On EPYC, adaptive threshold recorded 5, 6 and 6 misses.
In the [box mean experiment](../2026-12-26-p11-f32-swap-isolation/README.md#epyc-adaptive-threshold),
matching positions eliminated all 24 misses. Both slow subtract cases
missed 0/6 in isolation. On M5 the original Bayer and Accumulate
gaps failed to repeat consistently in isolation. The [M5 controls](../2026-12-26-p11-attribution/README.md)
also show variation across unrelated workloads. In the new reverse
run, Bayer reached 1.056× and 1.037×. Accumulate reached 0.808× and
0.924×. No M5 case had medians above 1.08 for both candidate copies
in the new reverse run. This does not clear the original failures.

## Scope and rollback

Independent technical review must cover the linked code, dispatch,
tests, evidence and residual risks. The maintainer's delegated review
applies only to these exact product inputs after CI. No other candidate
inherits this decision. Keep the release blocked. The Imgproc maintainer
should reopen or revert the swap if a target failure repeats, a new
correctness or route mismatch appears, or isolated comparisons show
a sustained algorithm loss at matched positions. Recheck the two
EPYC layout-sensitive paths when changing compiler or consumer links.

## Reproduction

- [Digests](review.meta.json) bind archives, binaries through their
  timing manifests and generated tables. E is the [first trial](../2026-12-26-p11-f32-swap/README.md),
  F the [sequential trial](../2026-12-26-p11-f32-swap-isolation/README.md),
  H the [attribution study](../2026-12-26-p11-attribution/README.md),
  J the [EPYC address study](../2026-12-26-p11-call-checks/epyc.md)
  and N the [independent repeat](../2026-12-27-p11-merge-review/README.md).
  E predates process end timestamps. We checked its CSV hashes, order,
  inventories and timings separately. It supplies historical context only.
- Read the space-separated series columns in study order from `targets.csv`
  for the same host and driver. The first and second stable series used
  for individual decisions are F/N on M5 and J/N on EPYC. Each `hits`
  column lists one-based rounds. `control_scatter` tests both directions.
  Compute deltas as the median of paired differences in microseconds.
- Reproduce the M5 reverse series with [the collector](../../../readme.md#超限原因复核)
  using candidate then baseline for `--builds`. Use the original
  single-threaded Release inputs with either `internal` or `full`.
  For replay, extract `m5-reverse.zip` and pass `swap-control` or
  `swap-full` to `--runs` and a new path to `--output`.
- For EPYC use J's four recorded links per build, checking executable
  SHA-256 before inspection. Locate the kernel with `nm -S` and
  disassemble with `objdump -d --no-show-raw-insn --disassemble=SYMBOL`.
  Remove line addresses, numeric references before symbol annotations
  and RIP displacements. Keep mnemonics, operands and symbol offsets.
  Hash the UTF-8 instruction lines joined by newlines without a trailing
  newline. Check the public and breakdown call sites against each entry.
