# P12.8.2 · Core recheck

**One of 716 comparable cases remained slower in every EPYC pair
across four relative positions.** U8 C1 reduceArgMin on a 1920×1080
input, reducing each row with first-index tie breaking, took 15.1%
longer by the balanced median. Its unpadded ratio was 1.147 with 5/6
misses and no same-binary misses. Keep this path under investigation.

Use the [same revisions](README.md), flags, warmups, iterations and
repeats as Imgproc with the `core_mat` driver. One series runs all
six orders of A, B and C. A and C run the original executable, B
runs the draft. Count every B/A and C/A ratio above 1.08.

| Series | B/A misses | C/A misses |
| --- | ---: | ---: |
| EPYC 9334, CPU 24 | 266/4,296 | 128/4,296 |
| M5 | 598/4,296 | 589/4,296 |
| M5 repeat | 389/4,296 | 516/4,296 |

No control series had a whole-suite median slowdown above 8%.
Some individual controls still exceeded the threshold. A control
outlier alone cannot explain a particular candidate miss.

## The 13 earlier six-round losses on EPYC

The prior ratios are from [P12.6](../2026-12-28-hotspots/epyc-9334/runtime.csv).
Each B/A column is a median of six paired ratios. L0 through L48
give misses per six new comparisons at each shift. Balanced divides
the median of the four B medians by the median of the four A medians.
The first B/A series is independent of all four position series.

| Case | Shape | Prior | B/A | Misses | L0 | L16 | L32 | L48 | Balanced |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scaleAdd | 32x32C1 | 1.094 | 1.004 | 0/6 | 0 | 0 | 0 | 1 | 1.001 |
| countNonZero | 32x32C1 | 1.128 | 1.011 | 0/6 | 1 | 0 | 0 | 2 | 1.000 |
| F32 max (one thread) | 640x480C1 | 1.250 | 1.000 | 0/6 | 0 | 0 | 0 | 6 | 0.998 |
| F32 min (one thread) | 640x480C1 | 1.221 | 1.006 | 0/6 | 0 | 0 | 0 | 6 | 0.999 |
| F32 max (default) | 640x480C1 | 1.251 | 0.999 | 1/6 | 0 | 0 | 0 | 6 | 1.000 |
| F32 min (default) | 640x480C1 | 1.223 | 1.004 | 1/6 | 0 | 0 | 0 | 6 | 0.998 |
| Normalize (default) | 1920x1080C1 | 1.093 | 1.341 | 6/6 | 5 | 0 | 0 | 0 | 0.999 |
| countNonZero | 1920x1080C1 | 1.109 | 1.002 | 0/6 | 0 | 0 | 0 | 1 | 0.997 |
| reduceArgMin | 1920x1080C1 | 1.141 | 1.147 | 5/6 | 6 | 6 | 6 | 6 | 1.151 |
| Normalize (one thread) | 1920x1080C3 | 1.096 | 1.347 | 6/6 | 6 | 0 | 2 | 0 | 1.002 |
| Normalize (default) | 1920x1080C3 | 1.096 | 1.344 | 6/6 | 6 | 0 | 0 | 0 | 0.999 |
| F32 max (one thread) | 1920x1080C1 | 1.267 | 1.000 | 0/6 | 0 | 0 | 0 | 6 | 1.001 |
| F32 max (default) | 1920x1080C1 | 1.267 | 1.000 | 0/6 | 0 | 0 | 0 | 6 | 1.000 |

Across the four positions 933/17,184 comparisons exceeded 8%.
The six F32 reduction rows each missed all six pairs at L48 and
none at L0, L16 or L32. The three U8 infinity normalizations still
missed all six initial pairs. The shared infinity norm is also
sensitive to position. In the 1920×1080 C1 single-input test the
unpadded ratio was 1.941 and the balanced ratio was 1.000. Keep
these layout risks visible. A balanced ratio by itself cannot
clear an individual case.

### Generated code

Compare [Core symbols](epyc-9334/symbols.csv) and
[try_norm](epyc-9334/norm-symbols.csv) across the original,
P12.6 and P12.7 builds. Hash the disassembled instruction text
after stripping addresses and RIP-relative displacements. This
compares structure only. The hash does not verify constant contents.
The probes for U8 scaleAdd, countNonZero, apply_normalize_u8, try_norm
and F32 reduce_axis1 retained the same structure. For the single
input U8 maximum, the seven-instruction loop in try_norm started
at 0xe7a00 in the original and 0xe4610 in the draft.

The U8 reduce_arg_axis1 minimum implementation changed from 5,591
to 5,349 bytes. The generated code contains an out-of-line Mat::step
call and different register allocation. The total calls fell from
16 to 9 including error-handling paths. This warrants a direct
experiment. It does not identify the cost of the step call alone.

[EPYC paired summary](epyc-9334/core.csv) · [Raw series](epyc-9334/core.zip) ·
[Four positions](epyc-9334/layout.csv) · [Manifest](epyc-9334/layout.meta.json) ·
[Raw links and timings](epyc-9334/core-layout.zip)

## M5 U8 inRange

Scalar bounds select the NEON path on the measured C1 cases. Two
sizes were slower in all 12 default pairs. The ten instructions
in the loop were byte-identical. The loop started at 0x1000f9fac
and 0x1000f9fe8 respectively. For a diagnostic relink, put a
padding symbol, apply_u8_scalar_bounds and another padding symbol
first using the archived order file. Divide 8,192 bytes between
the two pads to place the function at X = 0x100001d3c or
Y = 0x100001d78. The loop then starts at the original offsets
modulo 4,096. Keep all other named text symbol addresses fixed
within each pair of relinks. Rotate which position runs first
in each round. Verify both builds at both addresses.

| U8 C1 | Original | Repeat | B/A at X | B/A at Y | B(Y)/A(X) | B(X)/A(Y) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32×32 | 1.182 | 1.177 | 0.987 | 0.996 | 1.190 | 0.830 |
| 640×480 | 1.811 | 1.838 | 1.000 | 0.969 | 1.829 | 0.537 |
| 1920×1080 | 1.823 | 1.833 | 1.008 | 1.000 | 1.847 | 0.547 |

The slowdown followed the loop position in both binaries. Retain
all outliers. X had 635 B/A and 363 C/A misses, Y had 619 and
678, each out of 4,296. At 1920×1080 the sixth B/A pair at X
still exceeded 8%. This two-address Mach-O experiment is diagnostic.
It provides no performance waiver. No NEON source changed.

[M5 paired summary](apple-m5/core.csv) · [Original, repeat, X and Y](apple-m5/core.zip)

## Reproduction

Use the [header benchmark](../../../core_mat_header_benchmark.cpp)
with CMake Release, optimization and benchmarks enabled, OpenCV
comparison disabled. Extract each host's core.zip separately.
For each folder containing timing.json, run
`python3 -B ../../../internal/attribution.py --driver core_mat --runs FOLDER --output NEW.json`.
The CSV suffixes ba, ca and bc denote the numerator and denominator.
The over columns list round numbers, worst gives the maximum ratio.
The M5 cross-address columns reuse the X and Y samples.

For the EPYC placement study, use the same relink and relative shift
procedure as [P12.7](../2026-12-28-gcc-inlining/README.md#four-positions-on-epyc).
Injected bytes were 0/64/16/32 and 0/32/48/64 for the four shifts.
Use the existing Core CSV validation with the following driver and
probe list for this diagnostic. Run from this directory. The expected
exit code is 1 for threshold misses. Input errors return 2.

```sh
work=$(mktemp -d)
unzip -q epyc-9334/core-layout.zip -d "$work"
python3 -B - --driver core_mat --replay "$work/raw" --output "$work/out" <<'PY'
import sys
sys.path.insert(0, '../../../internal')
import gcc_layout as g
g.DRIVERS['core_mat'] = ('core_mat_header', g.DRIVERS['internal'][1])
g.PROBES = ('8try_normER', '15apply_scale_addIh', '17try_count_nonzero',
            '12reduce_axis1If', '18apply_normalize_u8', '16reduce_arg_axis1ILb0Eh')
sys.exit(g.main())
PY
cmp epyc-9334/layout.csv "$work/out/layout.csv"
cmp epyc-9334/layout.meta.json "$work/out/layout.meta.json"
```
