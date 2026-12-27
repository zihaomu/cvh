# P11.3N · Can the layout evidence justify a merge?

**Keep [PR #27](https://github.com/zihaomu/cvh/pull/27) in draft and
leave both Accumulate patches out of the product.** One EPYC kernel
has a confirmed placement effect. Neither change has enough evidence
for a merge exception. The [review procedure](../../../readme.md#性能优化的合入裁决)
keeps every original comparison. All four reviews returned 1.

## What repeated

A is the default Release baseline, B the candidate and C a new process
of A. Each entry counts pairs strictly above 1.08×. Both independent
series cover 204 supported cases × six pairs, plus the same unsupported
row. The EPYC layout counts cover another 4,896 pairs per experiment.
We kept the earlier layout experiments and collected fresh **default**
measurements. No position was selected for speed. Depth denotes the
second Accumulate trial, which specializes the operation and hoists
the input depth check.

| Review and archive | Earlier B/A | Earlier C/A | New B/A | New C/A | Layout B/A | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [M5 · F32 swap](apple-m5-swap.zip) | 121 | 256 | 218 | 206 | — | `retest` |
| [M5 · Depth](apple-m5-depth.zip) | 90 | 130 | 285 | 486 | — | `retest` |
| [EPYC · F32 swap](epyc-9334-swap.zip) | 48 | 41 | 34 | 12 | 183 | `retest` |
| [EPYC · Depth](epyc-9334-depth.zip) | 48 | 32 | 49 | 13 | 209 | `block` |

The [target table](targets.csv) gives medians of per-round ratios at
every covered size. B/C compares the candidate with a separately timed
copy of the baseline. The test for a repeated gain requires both ratios
below 1 in both series. A smaller median cannot erase a failed pair.

| Host and target | Earlier B/A | New B/A | New B/C | Target misses in both default series | Target layout misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 · F32 swap 640×480 | 0.777 | 0.787 | 0.744 | 0/12 | — |
| M5 · Weighted 640×480 | 0.547 | 0.535 | 0.513 | 0/12 | — |
| M5 · Weighted 1280×720 | 0.555 | 0.579 | 0.525 | 0/12 | — |
| M5 · Weighted 1920×1080 | 0.574 | 0.582 | 0.568 | 0/12 | — |
| EPYC · F32 swap 640×480 | 0.357 | 0.386 | 0.378 | 0/12 | 0/24 |
| EPYC · Weighted 640×480 | 0.928 | 0.927 | 0.922 | 0/12 | 2/24 |
| EPYC · Weighted 1280×720 | 0.905 | 0.905 | 0.907 | 0/12 | 1/24 |
| EPYC · Weighted 1920×1080 | 0.933 | 0.935 | 0.933 | 0/12 | 1/24 |

- **F32 BGR ↔ RGB.** At 640×480 there were no target misses
  in 24 default comparisons across both hosts or 24 EPYC layout comparisons. The
  new median reduction was 21.3% on M5 and 61.4% on EPYC. The EPYC
  target had a control miss in round four of the earlier series. The candidate
  reported `opencv_ui` on M5 and `avx2` on EPYC. The internal files record
  dispatch and a kernel note. They provide no separate observed ISA field.
- **Accumulate.** Only Weighted, U8 C1 to F32 at α = 0.125, is in the
  stable inventory. Its `scalar_baseline` label is fixed in the driver.
  It does not identify the executed instructions. The new median reduction
  ranged from 41.8% to 46.5% on M5 and 6.5% to 9.5% on EPYC. There
  were no target misses in 72 default comparisons. EPYC had 4/72
  in the layout series, ranging from 1.402× to 1.560×. The 16-byte
  pad missed at 640×480 in round six and 1920×1080 in round two.
  The 64-byte pad missed at both smaller sizes in round four. These
  are target misses. No collateral exception covers them.
  The earlier [full and focused tests](../2026-12-26-p11-accumulate-dispatch/README.md#acceptance)
  remain relevant to Add, Square and Product. EPYC had 3/24 target
  misses in full, 0/24 on repeat and 1/24 in isolation across the four
  operations. Treating the later clean run as a replacement would hide
  a measured loss.

## What prevents an exception

**M5 controls.** The new swap series had 206 positive C/A misses,
including the target in round four. The earlier target control missed
in round five. In the new Accumulate series the whole-suite median
C/A reached 1.187× in round one and 1.099× in round five. In these
two rounds alone the same executable had 173 and 114 positive misses.
These data establish variability. They cannot assign an individual
miss to scheduling, code layout or a particular instruction.

**EPYC sparse ConnectedComponents (F32 swap).** The [address experiment](../2026-12-26-p11-call-checks/epyc.md)
recorded 0/24 positive candidate misses at matched positions.
The restored median was 1.087× and the reversed median 0.912×.
At 320×240, the original and new suite runs each missed 5/6. Their medians were
1.089× and 1.097×. Zero padding reached 1.091×. All three medians
exceed the restored one, and the new maximum of 1.120× exceeds the
restored maximum of 1.115×. Across the four pads the counts were
5, 2, 0 and 0. The confirmed effect applies to the original
address pair. Its zero-padding copy is byte-identical.
It cannot explain the misses at a different pad or the earlier A/A
failure in round three. Stop adding branches to the sparse kernel.
Keep the case open for measurement review.

**EPYC Resize (Depth).** At 640×480 the F32 C4 nearest and exact nearest
variants at scale 0.75 both missed 6/6 in **each** serial series.
The new medians were 1.226× and 1.222×. Neither saw control scatter.
For each variant the four layouts recorded 6, 0, 0 and 0 misses. Changing addresses can change timing,
but these cases lack matching and reversal evidence. Neither can be
signed off on the strength of a better relink.

**Review boundary.** The positive `manual_review` test uses deliberately
constructed suite timings in a temporary directory and the real address
experiment. It retains all 18 misses and exit code 1. Neither host
produced that outcome in this study. The [tests](../../../common/test_gcc_layout.py)
also exercise clean input, target loss, changed kernels, reversed control
scatter, an extreme restoration outlier and invalid evidence.
No reviewer or maintainer has accepted a timing exception.

**Next decision.** Before another M5 candidate trial, reproduce the
same-binary control variation on an idle host. For the EPYC Depth
trial, isolate the four Weighted misses before spending time on
the Resize address tests. Keep the earlier failures in the record.
An additional unmodified run alone cannot clear either change.

## Evidence and replay

[Summary](summary.csv) · [Input, executable, tool and archive digests](review.meta.json)

- Swap uses `13902c2` → `1545fef`. Original series come from
  [M5 isolation](../2026-12-26-p11-f32-swap-isolation/README.md)
  and [EPYC call checks](../2026-12-26-p11-call-checks/epyc.md).
- Depth uses the `1545fef` executable as A and the archived
  [second Accumulate trial](../2026-12-26-p11-accumulate-dispatch/README.md)
  based on `2e3ab5d` plus `candidate.diff` as B. The executable
  hashes match each host's earlier series. These are reviews of
  those exact binaries. A new product revision needs fresh evidence.
- Both machines ran single-threaded on December 27. M5 used the default
  scheduler and EPYC used CPU 24. The repeat order was ABC, CBA, BCA,
  ACB, CAB, BAC. Each process used the stable profile, two warmups,
  twenty iterations and five repeats with the existing per-case overrides.
  The earlier M5 swap files predate process counters. The GCC layout
  logs record starts only. The review cannot infer missing counters
  or the exact end of the last relinked process.
- Each ZIP contains `repeat/timing.json`, 18 original CSVs and
  `review.json`. Across the four reviews, 16 independent invocations
  of the existing stable comparison agreed on every failing case and
  pair for B/A and C/A. The stable and release limits stay fixed.

Run from the repository root to reproduce the EPYC swap review.

```bash
base=benchmark/opencv_compare/results
work=$(mktemp -d)
for part in internal layout page; do
  unzip -q "$base/2026-12-26-p11-call-checks/epyc-$part.zip" -d "$work"
done
unzip -q "$base/2026-12-27-p11-merge-review/epyc-9334-swap.zip" -d "$work"
rc=0
python3 -B benchmark/internal/merge_review.py \
  --runs "$work/internal" --repeat "$work/repeat" --target CVTCOLOR/BGR2RGB_F32 \
  --layout "$work/raw" --placement "$work/page" --output "$work/replay.json" || rc=$?
test "$rc" -eq 1 && cmp "$work/review.json" "$work/replay.json"
```

For each remaining row, use a fresh directory and the corresponding
`inputs`, `file` and `target` in the metadata. Extract the archived
`internal/` and any `raw/` directories and the new ZIP. Omit
`--placement` and use `--layout` only for EPYC.
