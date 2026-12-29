# PR 35 · Resize and Core review

[Draft PR](https://github.com/zihaomu/cvh/pull/35) · [Original compiler and timing evidence](../2026-12-28-gcc-inlining/README.md)
· [Core results and placement experiments](core.md)
· [Repair candidates](repairs.md) · [Corrected ROI medians](roi.md) · [Final review and replay](decision.md)

**Decision.** Keep #35 and the independent U8 experiment #37 in
draft. Both host reviews flagged target pairs. The unchanged #35
product has one consistent EPYC Core loss. The repair speeds up
the affected U8 row and introduces slower F32 row reductions.

The original build uses `07e5882` (same product as `6b2da53`). The draft
uses the headers of `290c6ef`, still current at `1125fa8`. The first
Imgproc series and four EPYC links are the exact binaries from P12.7.
All timings use the stable profile with one thread, two warmups,
`--iters 20` and five repeats. Keep every comparison above 1.08.

## P12.8.1 · F32 nearest resize

Both 640×480 C1 cases use the scalar
[`resize_fallback_impl_typed<float>`](../../../../include/cvh/imgproc/resize.h)
through one tail jump from `resize_fallback`. Nearest and nearest exact
compute different source indices, then share the four-byte copy loop.
Their inputs, route and output checksums stayed fixed.

On the EPYC 9334 with GCC 13.3 pinned to CPU 24, the unpadded
B/A medians were 1.554 and 1.579, each with six misses. Neither
case missed any of the other 18 relative-position pairs.
The function was 2,090 bytes and 545 instructions in both builds.
Disassemble the exact `nm -S` address range using `objdump -d --no-show-raw-insn`.
Strip addresses, keep branch targets as symbol plus offset and replace
RIP-relative references with their contents, including both vector
constants, the double and the diagnostic string. The normalized text
is identical across the suite and diagnostic links.

### Single-function experiment

A shortened translation unit changed the calls to `Mat::step` and
register allocation. It was rejected before timing. The
[diagnostic archive](epyc-9334/resize.zip) contains the replacement
focus patch, linker script, normalized instructions and all 180 samples.
The patch retains the full source, selects only the original resize
measurement and omits the unsupported sentinel from the one-row output.

Rebuild with the original CMake flags and use GCC `-S` separately.
Check that reassembly reproduces the focused object and executable.
The diagnostic link uses `-Wl,-T,isolate.ld` to put the function section
before `.text`. Its natural diagnostic addresses are 0x7bc0 and 0x7ba0.
Add 4,096 to the two suite entries and the two isolated entries, in
that order. The four addresses are X = 0x9c700, Y = 0x8d350, 0x8bc0
and 0x8ba0. Insert single-byte NOP padding before the function label
and after its `.size` directive. Keep the total equal to the distance
from that build's isolated entry to X. All other named text symbols
and the caller stay fixed across the four controlled links of a build.

Each cell is a paired median from six rounds. Restored compares B(Y)
with A(X), reversed compares B(X) with A(Y). The final columns move
only one build from X to Y. These contrasts reuse observations.

| Case | Restored | Reversed | Within A | Within B | Placement reproduced |
| --- | ---: | ---: | ---: | ---: | --- |
| Nearest | 1.545 | 0.651 | 1.542 | 1.545 | Yes |
| Nearest exact | 1.582 | 0.630 | 1.582 | 1.588 | No |

Nearest passed the existing placement review. Its non-X/Y reverse
control outlier at 0x8ba0 remains recorded. For nearest exact the
fourth round at 0x8bc0 reached 1.403 and the reverse control at X
also exceeded the limit. The restoration and reversal point toward
placement, but that series fails the matched checks. Keep it unresolved
in the first series. The [independent repeat](decision.md#repeat-of-both-epyc-resize-experiments)
reversed both ratios again and retained matched control failures.
No resize implementation change.

### Replay

Run from this directory. The runners return 1 for recorded threshold
misses and 2 for invalid evidence. Inspect `placement_review` separately.

```sh
work=$(mktemp -d)
ref=../2026-12-28-gcc-inlining/epyc-9334
unzip -q "$ref/runtime-raw.zip" -d "$work/first"
unzip -q "$ref/layout-raw.zip" -d "$work/links"
unzip -q epyc-9334/resize.zip -d "$work/resize"
for case in nearest exact; do
    python3 -B ../../../internal/attribution.py --driver internal \
        --runs "$work/first" --layout "$work/links" \
        --placement "$work/resize/$case" --output "$work/$case.json"
done
```
