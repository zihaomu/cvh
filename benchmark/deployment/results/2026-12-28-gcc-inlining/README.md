# GCC inlining in YUV conversion and F32 Gaussian blur

**The five repeated losses disappeared on the tested GCC build.
The full performance gate remains open.** The P12.7 patch preserved
the P12.6 compile savings. On EPYC the original 5.03 s bare include
took 1.52 s, and the fixed BGR to RGB wrapper fell from 7.18 s to
2.62 s. All five targeted medians were within 1.2% of the original
in the six-round check. Two of the 30 individual pairs exceeded 8%.

Keep [PR #35](https://github.com/zihaomu/cvh/pull/35) in draft.
Two F32 C1 resize cases still missed every unpadded pair. The
[13 repeated Core findings](../2026-12-28-hotspots/README.md#runtime-checks-and-decision)
were outside this Imgproc study. No exception or release is implied.

## Why the generated code changed

The [P12.6 study](../2026-12-28-hotspots-layout/README.md) found five
cases with losses in all 24 comparisons. The U8 transform took a function
pointer. GCC had to propagate its value to specialize the four vector
conversions. The F32 vertical pass captured a changing offset and added a
lane number at each load. In the combined benchmark the compiler emitted
calls to both helpers inside the loops.

[The patch](https://github.com/zihaomu/cvh/commit/290c6efbdb058fa8b2488335b95e11fbdc88cc4a)
uses the conversion function as a C++17 template argument on the x86
Universal Intrinsics path. The Gaussian lambda now takes a single index
in float elements. This preserves the arithmetic order, dispatch checks
and scalar tails. There are no additional flags, ISA kernels or API changes.

The [call inventory](epyc-9334/calls.csv) counts direct call instructions
in the linked Imgproc benchmark. Use `nm -S` followed by
`objdump -d --disassemble=SYMBOL` for the recorded symbols.
Each cell gives the original count and the count after applying just
the three-header patch to the [four prior configurations](../2026-12-28-hotspots-layout/README.md#building-each-change-separately).

| Configuration | BGR → YUV transform | YUV → BGR transform | Vertical accumulation | YUV → BGR pack |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| Color only | 0 → 0 | 1 → 0 | 3 → 0 | 0 → 2 |
| Core only | 1 → 0 | 1 → 0 | 3 → 0 | 0 → 3 |
| Combined | 1 → 0 | 1 → 0 | 3 → 0 | 0 → 3 |

These are static counts. The row functions had no indirect calls in
these builds. GCC still made different decisions for the smaller packing
helper. This evidence covers GCC 13.3 on the EPYC 9334 with the default
C++17 Release flags. Other compilers and translation units can differ.

### Selecting the change

The [screening run](epyc-9334/screen.csv) measured all 204 comparable
cases once per build against a common original run. Numbers below divide
candidate time by original time. The last column includes every case
over 1.08. These single runs guided selection only.

| Build | BGR → YUV | YUV → BGR | F32 C1 | F32 C3 | F32 C4 | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard C++ (`p127-static`) | 1.000 | 1.009 | 0.989 | 0.982 | 0.977 | 5 |
| Force transform and vertical lambda (`p127-force`) | 0.998 | 1.007 | 0.988 | 0.990 | 0.984 | 6 |
| Also force pack (`p127-both-pin`) | 1.000 | 1.003 | 0.982 | 0.985 | 0.980 | 9 |
| Standard C++ with pack arguments by value (`p127-both-value`) | 1.008 | 1.034 | 0.981 | 0.987 | 0.986 | 3 |

The two force trials added GCC `always_inline` to the P12.6 helpers.
Their small timing differences do not justify compiler-specific code.
Passing vectors by value left pack calls in both directions. Only the
standard version remains in the draft. See [headers and binary hashes](epyc-9334/builds.csv).

## Consumer compile times

Four serial compiles per cell, median seconds. Changes compare P12.7
against the original. The three sets of headers are `07e5882`, `a093bcf`
and `290c6ef`. Use the [same eight sources and timing method](../2026-12-28-hotspots/README.md#reproducing-the-comparison).
Run them in shuffled order each round. Within each case compile the three
versions in table order for rounds 1 and 4, reversed for rounds 2 and 3.
Pin GCC to CPU 24. Build without PCH and exclude linking from timings.

| Source | GCC original | P12.6 | P12.7 | Change | M5 original | P12.6 | P12.7 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Include basic_op.h | 5.03 | 1.53 | 1.52 | -69.8% | 1.28 | 0.77 | 0.71 | -44.4% |
| Direct add | 5.01 | 2.64 | 2.64 | -47.4% | 1.36 | 1.08 | 1.19 | -12.3% |
| Return a + b | 5.10 | 4.27 | 4.26 | -16.4% | 1.73 | 1.66 | 1.72 | -1.0% |
| BGR → RGB, fixed | 7.18 | 2.61 | 2.62 | -63.5% | 3.38 | 1.68 | 1.73 | -48.8% |
| BGR → gray, fixed | 7.15 | 2.64 | 2.67 | -62.7% | 3.45 | 1.80 | 1.82 | -47.3% |
| Conversion, runtime | 7.16 | 7.07 | 7.11 | -0.6% | 3.40 | 3.40 | 3.37 | -0.8% |
| Preprocess, fixed | 3.53 | 3.31 | 3.28 | -7.1% | 4.07 | 2.28 | 2.31 | -43.3% |
| Preprocess, runtime | 8.28 | 8.15 | 8.14 | -1.6% | 3.98 | 3.82 | 3.98 | 0.0% |

On GCC the bare include still produced a 5,976-byte object with zero
MatOp vtables. Neither fixed color wrapper emitted YUV symbols on either
host. The 48 full preprocessing outputs matched the reference digests.
Runtime-selected conversions still include the general dispatcher.
There was no change in the Core headers between P12.6 and P12.7.
Treat differences between those two sets of Core timings as measurement
variation. Paths embedded by assertions can affect object sizes.

[EPYC samples](epyc-9334/samples.csv) · [EPYC inputs](epyc-9334/meta.json) ·
[M5 samples](apple-m5/samples.csv) · [M5 inputs](apple-m5/meta.json)

## Runtime checks

Both hosts used Release builds, one thread, two warmups, 20 iterations
and five repeats per process. The stable Imgproc profile has 204
comparable cases. Run [attribution.py](../../../internal/attribution.py)
with `--driver internal`, `--builds` pointing to the original and P12.7
builds and a fresh `--work` directory. Use `--cpu 24` on Linux. A and C
are independent runs of the original, B is P12.7. Run all six orders.
Every time above 1.08 times A counts. Median B/A below uses paired ratios.

| Host | All B/A misses | C/A misses | Five cases B/A | Five cases C/A | Cases missing all six B/A |
| --- | ---: | ---: | ---: | ---: | ---: |
| EPYC | 36/1,224 | 22/1,224 | 2/30 | 0/30 | 2 |
| M5 | 197/1,224 | 201/1,224 | 6/30 | 6/30 | 0 |

| 640×480 case | EPYC B/A | Misses | M5 B/A | Misses |
| --- | ---: | ---: | ---: | ---: |
| BGR → YUV U8 | 1.000 | 1/6 | 0.989 | 1/6 |
| YUV → BGR U8 | 1.008 | 0/6 | 1.053 | 1/6 |
| Gaussian F32 C1 | 0.992 | 0/6 | 0.992 | 1/6 |
| Gaussian F32 C3 | 1.001 | 1/6 | 1.040 | 2/6 |
| Gaussian F32 C4 | 1.012 | 0/6 | 1.012 | 1/6 |

The EPYC BGR → YUV case reached 1.090 in round six and Gaussian C3
reached 1.213 in round two. The two six-round losses were F32 C1
nearest and nearest exact resize at scale 0.75, with median ratios
1.554 and 1.579. These differ from the earlier C4 findings.
On M5 the YUV change is outside the active architecture. The control
counts give context for the variability without removing any misses.

All checksums, reported dispatch and route notes matched within each
host. A public entry with an unknown ISA does not establish the executed
ISA. The Gaussian rows retain the frozen `3x3_F32C*` identifiers.
The [benchmark](../../../imgproc_header_benchmark.cpp) calls
`Size(5, 5)` and reports `gauss5x5_ring_f32`.

- [EPYC paired times](epyc-9334/runtime.csv) · [Order and hashes](epyc-9334/internal-timing.json) · [Raw runs](epyc-9334/runtime-raw.zip)
- [M5 paired times](apple-m5/runtime.csv) · [Order and hashes](apple-m5/internal-timing.json) · [Raw runs](apple-m5/runtime-raw.zip)

Both hosts passed 34 focused tests each with optimization enabled and
disabled. The new test compares strided source and destination ROIs
against a scalar result for C1, C3 and C4, including vector tails.
Both hosts also passed 48 OpenCV contract tests. M5 passed 235 Core
and 239 Imgproc tests plus the Core and Imgproc header and ODR checks.
No tolerances changed. GCC also warned about the unchanged Core
`reduce_axis1` four-element array. Its `try_reduce` caller rejects
channel counts outside 1 through 4. The warning remains separate from
this Imgproc change.

## Four positions on EPYC

In P12.6 these five rows missed 120 of 120 comparisons.
The P12.7 diagnostic recorded 5 of 120, with no persistent losses.
The earlier and current experiments both cover four positions. The
pairing method differs as described below. Each ratio divides the
median of four candidate medians by its original counterpart.
Each L column counts misses in six pairs.

| Case | P12.6 ratio | P12.7 ratio | L0 | L16 | L32 | L48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BGR → YUV U8 | 1.289 | 1.000 | 1 | 0 | 0 | 0 |
| YUV → BGR U8 | 1.336 | 1.007 | 1 | 1 | 0 | 0 |
| Gaussian F32 C1 | 1.617 | 0.999 | 0 | 0 | 0 | 1 |
| Gaussian F32 C3 | 1.681 | 1.003 | 0 | 0 | 0 | 0 |
| Gaussian F32 C4 | 1.698 | 1.011 | 0 | 0 | 1 | 0 |

Across the full suite, 241 of 4,896 comparisons exceeded 8%.
Gaussian C3 is the only target classified as `within_limit`. The other
four remain `unresolved` because of individual misses.
The two F32 C1 resize cases each missed all six L0 pairs and zero
of the other 18. Their balanced ratios were both 0.997. A changed
position alone does not identify a responsible kernel.

The unmodified layout command stopped before timing because the two
executables needed different padding amounts. For this diagnostic the
link step used the existing `gcc_layout.relink` on each build. Each
executable was then indexed by the measured change in symbol address
modulo 64 relative to its own unpadded link. This matches relative
movements. The two binaries can have different starting addresses.

| Measured shift (L) | Original padding in bytes | P12.7 padding in bytes |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 16 | 64 | 48 |
| 32 | 16 | 64 |
| 48 | 32 | 16 |

To reproduce, keep the first four distinct links from each build.
For each link compute `(address - original_address) % 64` for every
probe and all three functions in the call inventory. Require the same
shift for every symbol in that link, unchanged lengths, a byte-identical
L0, and all four shifts. Retain the injected amount in `link_pad_bytes`
and the three symbol addresses and sizes in `hotspots` in `links.json`.
Give each link and its manifest entry the measured shift as its key in
ascending order. Run the existing layout schedule and validation. The
`pad` column and L labels here refer to those shifts. Both builds kept
all four binaries and all six rounds. This is a separate diagnostic from
the identical-padding comparison in P12.6.

[All 204 cases](epyc-9334/layout.csv) · [Manifest](epyc-9334/layout.meta.json) ·
[Raw links and timings](epyc-9334/layout-raw.zip)

### Replay

Run from this folder using an empty scratch directory. The unmodified
runners return 1 for the reported threshold misses and 2 for invalid input.

```sh
work=$(mktemp -d)
for host in apple-m5 epyc-9334; do
    unzip -q "$host/runtime-raw.zip" -d "$work/$host"
done
unzip -q epyc-9334/layout-raw.zip -d "$work/layout"
python3 -B ../../../internal/gcc_layout.py --driver internal \
    --replay "$work/layout" --output "$work/out"
cmp epyc-9334/layout.csv "$work/out/layout.csv"
cmp epyc-9334/layout.meta.json "$work/out/layout.meta.json"
python3 -B ../../../internal/attribution.py --driver internal \
    --runs "$work/epyc-9334" --layout "$work/layout" --output "$work/epyc.json"
python3 -B ../../../internal/attribution.py --driver internal \
    --runs "$work/apple-m5" --output "$work/m5.json"
```
