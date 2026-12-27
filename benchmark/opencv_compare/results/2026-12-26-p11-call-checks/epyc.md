# P11.3J · EPYC sparse connected components

**The 8.89% slowdown reproduced on the original link. Moving the
same kernel reproduced the gap and reversing its positions reversed
the result.** Keep the miss. This evidence supports a placement effect
and does not justify editing connected components or changing the
default compiler flags.

## Original and isolated measurements

AMD EPYC 9334, GCC 13.3, Release, CPU 24, one thread. A is `13902c2`,
B is `1545fef` and C reruns A. Each process measures the same 320×240
continuous U8 mask with eight-connectivity, reused labels, two warmups
and five repeats of 20 calls. The internal driver reports the median
repeat. The time columns below are medians over six processes. The
ratio column is the median of six paired B/A ratios.

| Comparison | A µs | B µs | B/A | B/A > 1.08 | C/A > 1.08 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Earlier suite](../2026-12-26-p11-attribution/epyc-internal.zip) | 92.03 | 100.19 | 1.087× | 5/6 | 0/6 |
| [Fresh suite](epyc-internal.zip) | 92.35 | 100.44 | 1.089× | 5/6 | 1/6 |
| [Isolated](epyc-focused.zip) | 101.51 | 92.70 | 0.913× | 0/6 | 0/6 |
| [Isolated repeat](epyc-page.zip) | 100.75 | 92.19 | 0.915× | 0/6 | 0/6 |

The earlier B misses occurred in rounds 1, 3, 4, 5 and 6. The new ones
occurred in 1, 2, 3, 4 and 6. In round 3, C took 152.34 µs against
92.14 µs for A. Keep that control failure as well. Every target row
reported `public_header_scalar`, observed ISA unknown, and checksum
`6527299891147402883` for the label bytes XOR component count.

**Whole-suite layout check.** Relinking unchanged objects with 0, 16,
32 and 64 bytes of padding gave 5, 2, 0 and 0 misses respectively
for this case. The B/A medians were 1.091×, 1.019×, 1.029× and 0.950×.
Moving the whole image also changes unrelated code. Pairing those same
samples by the target's offset modulo 64 still left 3/24 misses. These
regrouped comparisons reuse the measurements and have different timing
order. They do not replace the scheduled comparisons.

## Moving the hot function

The 320×240 case calls GCC's 2,101-byte `connected_components_kernel`
clone ending in `.constprop.0`. Disassembly of `append_v01_region_rows`
shows three direct calls to this clone. The separate statistics case
uses the general implementation. The [symbol records](epyc-symbols.csv)
include the actual clone entry, caller, size and normalized instruction
digest. All 26 links have the same normalized digest for the clone.
This digest ignores addresses and PC-relative displacements. It checks
instruction structure and is distinct from the executable hash.

The isolated driver changes placement. In the suite A and B start at
`0x38c60` and `0x38bb0`. In isolation they start at `0x38bf0` and
`0x38c40`. Two experiments changed the clone's position within each
isolated build while holding the addresses and sizes of 1,622 other
named text symbols fixed **within that build and experiment**.

| Placement comparison | Paired B/A | Misses |
| --- | ---: | ---: |
| Match A and B at each of four offsets modulo 64 | 0.955–0.997× | 0/24 |
| Restore suite offsets modulo 64, A at 32 and B at 48 | 1.028× | 2/6 |
| Match A and B at each of four link addresses | 0.960–1.001× | 0/24 |
| Restore suite offsets modulo 4,096, A at `0xc60` and B at `0xbb0` | 1.087× | 4/6 |
| Reverse the preceding two positions | 0.912× | 0/6 |

The address experiment moved the clone between `0x39c60` and
`0x39bb0` in **each revision**. A took 92.38 and 101.32 µs respectively,
while B took 93.07 and 100.78 µs. The six paired ratios for the second
position over the first had medians of 1.084× for A and 1.086× for B.
The position affected both revisions. These measurements do not identify
a specific cache, predictor or page mechanism.

See the [raw case timings](epyc-timings.csv), [contrasts](epyc-pairs.csv)
and [metadata](epyc.meta.json). Contrasts across positions reuse
samples within a session. Treat them as additional views of the same runs.
The entire ordinary suite still had 48/1,224 B/A and 41/1,224 C/A
misses. The [layout experiment](epyc-layout.zip) recorded 183/4,896
misses across all cases. Both acceptance reports returned 1.

## Verification and reproduction

1. Use the [same builds](../2026-12-26-p11-f32-swap/README.md#measurement-and-replay)
   and [paired collector](../../../readme.md#超限原因复核). To replay
   from the repository root, unpack the fresh suite and layout archives
   into `$work`, then run the following. Omit `--layout` and use a new
   output name for the serial report. Compare the JSON hashes against
   `epyc.meta.json`. The stable benchmark report independently returned
   the same serial counts and passed its inventory and checksum checks.

```bash
python3 -B benchmark/internal/attribution.py --driver internal \
  --runs "$work/internal" --layout "$work/raw" --output "$work/joint.json"
```

2. For isolation use the [earlier focus patch](../2026-12-26-p11-f32-swap-isolation/epyc-9334/focus.zip)
   on a scratch copy of `imgproc_header_benchmark.cpp`. Set
   `CVH_FOCUS=CONNECTED_COMPONENTS`. Use the recorded stable flags and
   CPU for every process. Both focused archives contain a first set
   of 18 unmodified isolated runs followed by 72 placement runs.
   Each `timing.json` preserves the build identities, sample order,
   offsets, run times and hashes.
3. Emit assembly with GCC `-S` using the original Release flags and
   includes. Before adding padding, assemble and relink. Both objects
   and both binaries must reproduce the original focused hashes.
   The clone is inside `.text`. Insert `.fill N,1,0x90` before its
   entry label and the remaining padding after its `.size` directive.
   Keep the total at 64 bytes for the first experiment and use
   `N = 0, 16, 32, 48`. For the second, keep 4,352 bytes total and
   choose `N` as the desired link address minus that revision's
   isolated address. Targets are `0x39c60`, `0x39bb0`, `0x39bf0`
   and `0x39c40`. Verify the call sites with `objdump` and the symbol
   inventory with `nm -S --defined-only` before measuring. All
   assembly and link changes were confined to diagnostic builds.
