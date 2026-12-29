# P12.9 · Cost of including basic_op.h

**GCC took 1.52 s instead of 5.00 s to compile an otherwise empty
file including `cvh/core/basic_op.h`.** All four paired builds were
faster. The gain depends on the code a consumer uses. Direct addition
saved 2.40 s. The full preprocessing file saved only 0.01 s.

[PR #38](https://github.com/zihaomu/cvh/pull/38) isolates the Core
change from [#35](https://github.com/zihaomu/cvh/pull/35). Compare
[main](https://github.com/zihaomu/cvh/commit/6b2da53428beaf95a1625e3c14b8641afc9f9150)
with [the corrected candidate](https://github.com/zihaomu/cvh/commit/ce020d17ddb83581b90ad30597a9964562964062).
The three changed product files are mat.h, mat.inl.h and
detail/mat_expr_impl.hpp. Color conversion, filtering, reduction,
SIMD kernels, public signatures and build options are unchanged.

**Decision.** Accept the compile-time measurement. Keep #38 in draft.
F32 compound multiplication exceeded the runtime limit in both
independent series on EPYC. Small rows remained slower with matching
dispatcher addresses. The 8% checks remain in force. This report
does not approve a release.

## Single translation unit

Each cell gives the two median compiler wall times in seconds and
the change relative to main. Peak compiler RSS is in MiB. Values use
four rounds per case and version. Percentages use the unrounded
medians. The measurements exclude linking and dependency preparation.

| Consumer | M5, Clang 21 | M5 RSS | EPYC 9334, GCC 13.3 | EPYC RSS |
| --- | ---: | ---: | ---: | ---: |
| Include only | 1.263 → 0.689 (−45.5%) | 208 → 177 | 4.997 → 1.516 (−69.7%) | 412 → 349 |
| `add(a,b,c)` | 1.350 → 0.946 (−29.9%) | 219 → 205 | 5.013 → 2.609 (−48.0%) | 412 → 399 |
| Return `a + b` as Mat | 1.894 → 1.732 (−8.6%) | 231 → 228 | 5.050 → 4.287 (−15.1%) | 412 → 403 |
| `value += a + b` | 1.703 → 1.624 (−4.6%) | 231 → 227 | 5.056 → 4.246 (−16.0%) | 412 → 403 |
| [Preprocess](../../preprocess.cpp) | 3.882 → 4.095 (+5.5%) | 320 → 326 | 3.514 → 3.504 (−0.3%) | 395 → 395 |

On M5, preprocessing compiled faster in two rounds and slower in
two. Only the bare include and direct addition improved in all four
M5 pairs. On GCC all four pairs improved for every arithmetic file.
The 16 preprocessing executions matched their respective hosts'
frozen 602,112-byte output digests. A developer pays for a translation
unit when it needs recompilation. These data do not estimate a whole
project's clean or incremental build.

### Why the include became cheaper

The header no longer constructs unused expression operations at
startup. Inline virtual declarations and lazy operation instances
allow GCC to omit the unused evaluation paths. The GCC include-only
object went from 293,072 to 5,976 bytes. MatOp virtual table symbols
fell from five to zero. On M5 both objects were 336 bytes with no
such symbols. The two M5 expression objects grew by about 8 KB each.
These are relocatable object sizes. Linked deployment costs require
[separate measurements](../../README.md).

The [first split](https://github.com/zihaomu/cvh/commit/044004a4870519f22e85ba30572d6108848a9d6d)
was rejected during independent review. It compiled the bare header
in 1.521 s on GCC, but a mat.h-only consumer lacked definitions of
seven inline virtual functions. See the
[C++17 one-definition rule](https://www.ece.uvic.ca/~frodo/cppdraft/n4659/html/basic.def.odr#3).
The corrected version makes all non-pure virtual definitions visible
from mat.h, shares the same operation identities between files, and
binds the arithmetic and composition functions when the first MatOp
is constructed. This adds indirect calls, so the runtime probes below
include both compound assignments and composed expressions.
The initial measurements remain separate and do not enter the table.

[Initial M5](apple-m5/initial-compiler.csv) · [Metadata](apple-m5/initial-compiler.meta.json)
· [Initial EPYC](epyc-9334/initial-compiler.csv) · [Metadata](epyc-9334/initial-compiler.meta.json)

## Runtime and correctness

Both hosts passed the five expression tests and three-file ODR test
with optimization on and off. The ODR executable uses a mat.h-only
consumer, six qualified base member calls and a saved expression
evaluated at shutdown. Both hosts passed the 48 upstream contract
tests and the ASan/UBSan ODR check. On M5 the full optimized Core
and Imgproc counts were 235 and 237. Both local optimization modes
also passed the header and module checks.

### Expression calls

For `value *= a + b` on F32 C1 at 640×480, the first EPYC series
measured 72.92 → 84.67 µs and the repeat 73.39 → 85.20 µs. Each
time is the median of six process medians. The paired ratios were
1.160 and 1.161. All 12 B/A comparisons exceeded 1.08, with zero
C/A misses. The two B/C medians were 1.167 and 1.165. At 32×32
the B/A medians were 1.130 and 1.148 with 11/12 misses.
The same operation had no B/A misses at either size on M5.

| Host | Series | Expression B/A | Expression C/A | Median above 1.08 |
| --- | --- | ---: | ---: | ---: |
| M5 | Original | 36/240 | 20/240 | 1/40 |
| M5 | Repeat | 16/240 | 20/240 | 0/40 |
| EPYC | Original | 35/240 | 15/240 | 4/40 |
| EPYC | Repeat | 27/240 | 16/240 | 2/40 |

The other median misses cleared on repeat. They were F32 composed
addition on M5 and F32 direct addition and expression assignment
on EPYC, all at 32×32. The probe reports `opencv_ui` for the last
operation of the F32 compound multiplication. It does not measure
the overhead of the indirect call in isolation.

### Full Core suite

Keep all 716 comparable cases. The 56 direct arithmetic cases are
ADD, SUBTRACT, MULTIPLY and DIVIDE, across all available variants.
The prior column uses the 13 EPYC cases with six misses in the
[earlier combined study](../2026-12-28-hotspots/epyc-9334/runtime.csv).
Each cell counts individual comparisons above 1.08.

| Host | Series | Core B/A | Core C/A | Direct B/A | Direct C/A | Prior B/A |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M5 | Original | 500/4,296 | 869/4,296 | 33/336 | 38/336 | 13/78 |
| M5 | Repeat | 667/4,296 | 581/4,296 | 41/336 | 31/336 | 13/78 |
| EPYC | Original | 230/4,296 | 177/4,296 | 7/336 | 8/336 | 74/78 |

No direct EPYC arithmetic case had a B/A median above 1.08.
On M5, the median for U8 matrix multiplication at 1920×1080 C1
moved from 1.089 to 0.987, and 640×480 C3 from 1.021 to 1.091.
No M5 Core case missed all six pairs in either series.

EPYC had 13 six-pair losses in the full suite, nine among the
earlier 13. All 13 earlier cases had at least five misses. These
other code paths require separate attribution. The split leaves
their source unchanged. Earlier conclusions from different binaries
cannot prove the cause of the current misses.

[M5 expressions](apple-m5/expressions.csv) · [Core](apple-m5/core.csv)
· [Raw data](apple-m5/runtime.zip)
· [EPYC expressions](epyc-9334/expressions.csv) · [Core](epyc-9334/core.csv)
· [Raw data](epyc-9334/runtime.zip)

### EPYC multiplication placement

The full expression still takes extra time on small inputs after
matching the address of the multiplication dispatcher. No arithmetic
implementation was changed to tune these results.

| F32 `value *= a + b` | Same-address B/A medians | Same-address misses | B(Y)/A(X) | B(X)/A(Y) |
| --- | ---: | ---: | ---: | ---: |
| 32×32 | 1.111–1.129 | 19/24 | 1.257 | 1.007 |
| 640×480 | 1.014–1.023 | 1/24 | 1.181 | 0.874 |

At 640×480, moving just the dispatcher from X to Y within the
baseline cost 16.2%. Within the candidate the cost was 15.4%.
Placement explains much of the large-input difference. A control
at X and a candidate pair at 0x7930 still missed. At 32×32 the
medians at X were 419.5 and 470.75 ns. Matching this function alone
does not control the caller, other functions or all machine state.
There is no waiver and no attribution of the entire residual to a
particular indirect call.

[Address contrasts](epyc-9334/placement.csv) ·
[Link identities, normalized instructions and 72 raw runs](epyc-9334/placement.zip)

To reproduce, use GCC `-S` on the same expression probe. Check that
assembling and linking the unmodified output reproduces each executable
byte for byte. Locate the local 22,136-byte
`dispatch_mat_mat_binary_arith_ui` specialization for matrix multiplication,
whose exact symbol is in links.json. Its original entries were 0x4a50
and 0x6920. The controlled addresses are X = 0x7a50, Y = 0x7920,
0x7900 and 0x7930. X and Y retain the original offsets modulo 4096.

Insert one-byte NOP padding before the function label to reach the
requested address. After its `.size`, add padding equal to X minus
that address. Verify that all other named text symbols retain their
addresses within the four links of each build. Disassemble the exact
symbol range. Represent branches by symbol and offset, resolve both
nine-entry jump tables to function offsets, compare referenced vector
and scalar constants and normalize the source directory in diagnostic
strings. The resulting 5,087 instructions match across all ten links.
Use the [existing schedule](../../../internal/gcc_layout.py) with
roles ABC and the four addresses above, pinned to CPU 24. Compare
like-numbered rounds. Cross-address contrasts reuse observations.

## Reproduce

[Standalone consumers and runtime probe](consumers.zip)
· [M5 compilation](apple-m5/compiler.csv) · [Metadata](apple-m5/compiler.meta.json)
· [EPYC compilation](epyc-9334/compiler.csv) · [Metadata](epyc-9334/compiler.meta.json)

Use the [P12.6 single-file procedure](../2026-12-28-hotspots/README.md)
and [measurement helpers](../../measure.py). The `main` and `core`
column values identify `6b2da53` and `ce020d1` in the corrected tables.
The existing `07e5882` baseline snapshot has identical product headers,
benchmark sources and test inputs to main. Verify the include hashes
by sorting relative paths and hashing lines of the form
`<sha256>  <relative-path>\n`. The initial CSVs use `044004a` for core.

Compile one file at a time, without PCH or a compiler cache.
Use `c++ -std=c++17 -O3 -DNDEBUG -DUSE_CVH -Iinclude -Iinclude/cvh/3rdparty/opencv_intrin -Ibenchmark/deployment -c`.
Measure basic, add, expr, compound and preprocess in the recorded
order. The first and fourth rounds run main first. Reverse the two
versions in rounds two and three. Count MatOp virtual table entries
with `nm` and link preprocess with its own version of main.cpp.
Use CPU 24 on EPYC and the default scheduler on M5.

Build `expressions.cpp` with the same optimization flags, both include
directories and `-Ibenchmark`. For both runtime studies, run A and C
from the same original executable and B from the candidate, one thread,
in orders ABC, CBA, BCA, ACB, CAB and BAC. Each run uses two warmups
and five groups of 20 calls. The probe checks every output element
against the expected value after 102 calls. Its input sums equal one
to avoid saturation or overflow across calls. Each CSV retains the
checksum and last dispatch tag. This tag alone cannot establish
the executed ISA.

Build the existing `cvh_benchmark_core_mat_header` target in CMake
Release with optimization and benchmarks on, tests and OpenCV comparison
off. Use the [existing attribution driver](../../../internal/attribution.py)
with `--driver core_mat`. From this directory, extract a host's runtime
archive and pass the extracted core directory to
`python3 -B ../../../internal/attribution.py --driver core_mat --runs DIR --output NEW.json`.
The recorded misses produce exit code 1. Input errors produce 2.

Each ratio is a median of the six paired elapsed-time ratios.
B/A compares the candidate with main, B/C uses the second run of main,
and C/A checks the same executable against itself. An over column
lists every one-based round strictly above 1.08. Every timing remains
in its original series. Control variability grants no release exception.
