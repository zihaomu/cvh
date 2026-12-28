# Compiling arithmetic and color conversions

**[Experimental branch](https://github.com/zihaomu/cvh/pull/35) · [Runtime checks failed](#runtime-checks-and-decision).**

The main saving comes from skipping unused code generation. On GCC
the cost of including `basic_op.h` fell by 3.49 s. On Apple Clang the
original [model input source](../../preprocess.cpp) compiled 1.57 s
faster with the same literal color code. No new API or build flag is needed.

## Four paired Release builds

Each timing and memory column shows the baseline and candidate medians. A negative percentage
means less time. RSS is peak compiler memory. These measurements cover a
single object, so project build and link times will differ.

| Translation unit | M5 seconds | Change | RSS MiB | EPYC seconds | Change | RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Include basic_op.h only | 1.11 → 0.65 | -41.6% | 207 → 177 | 5.01 → 1.52 | -69.6% | 412 → 349 |
| Direct add(a, b, c) | 1.34 → 0.91 | -32.0% | 219 → 205 | 5.00 → 2.63 | -47.5% | 412 → 399 |
| Return a + b as Mat | 1.56 → 1.50 | -3.7% | 230 → 228 | 5.08 → 4.28 | -15.6% | 412 → 404 |
| BGR → RGB, constant | 3.19 → 1.61 | -49.6% | 302 → 231 | 7.16 → 2.61 | -63.5% | 404 → 392 |
| BGR → gray, constant | 3.05 → 1.57 | -48.6% | 301 → 232 | 7.16 → 2.63 | -63.2% | 404 → 393 |
| Conversion code from caller | 3.00 → 3.11 | +3.8% | 298 → 300 | 7.15 → 7.05 | -1.4% | 404 → 401 |
| Preprocessing, constant | 3.64 → 2.06 | -43.3% | 327 → 259 | 3.52 → 3.31 | -6.0% | 395 → 400 |
| Preprocessing, runtime | 3.53 → 3.72 | +5.4% | 327 → 325 | 8.27 → 8.20 | -0.9% | 432 → 432 |

The isolated fixed-code swap object went from 339 YUV symbol lines to
zero on M5 and from 349 to zero on EPYC. The larger preprocessing file
already had zero on the GCC baseline. This explains why its improvement
is much smaller than that of a standalone wrapper. The M5 runtime-code
wrapper and preprocessing file took 3.8% and 5.4% longer in this sample.
Allow for run-to-run variation and budget for the general path if your
application chooses a code at runtime.

All 32 linked runs across the two hosts, revisions and conversion modes
matched their host's reference for the complete 602,112-byte output.
The two source files perform a 1080p resize to 224×224, channel exchange
and normalization into a float32 NCHW tensor.

## What changed

**Arithmetic.** A file that included `basic_op.h` without calling an
operator still emitted five MatOp virtual tables under GCC. They referenced
code for evaluating expressions, including arithmetic and comparison.
Moving the four operation objects to first use alone still took 5.07 s
in a diagnostic compile. Marking the virtuals inline at their declarations
while retaining the eager objects took 5.02 s. Combining the changes lets
the compiler omit all five tables in the include-only object.

A single operation object now serves every translation unit in the program.
Its storage remains valid during static destruction. Direct `add` and
`a + b` have different costs because the latter constructs an expression.
The [mixed-header test](https://github.com/zihaomu/cvh/blob/a093bcfa89672236b08d7caf86724eb05bbed54e/test/smoke/cvh_core_header_odr_main.cpp)
uses an expression from another file, consumes it through `mat.h` alone
and evaluates it again at program exit.

**Color.** Previously, constant and runtime calls could both pull in the
whole color dispatcher. A trial separating packed colors from YUV layouts
still left 83 symbols containing “yuv” in the M5 swap object. A small
switch before the shared in-place guard isolates BGR↔RGB and BGR/RGB to
gray. The implementation reuses the existing kernels. Other codes continue
through general dispatch. A translation unit that also accepts arbitrary
runtime codes still needs those kernels.

## Compiler profiles

One extra instrumented build per revision on each host isolates the
expensive phases. These counters overlap. Keep them separate from ordinary
wall times and from compiler RSS.

- [GCC 13.3, EPYC](epyc-9334/compiler.csv) with `-ftime-report` on the
  bare include spent 4.39 → 0.13 s in optimization and generation.
  Parsing took 3.42 → 3.45 s and template instantiation took 1.61 → 1.70 s.
  The object shrank from 292,592 to 5,976 bytes. GCC's memory column
  reports allocations, in the units printed by GCC.
- [Apple Clang 21, M5](apple-m5/compiler.csv) with `-ftime-trace`
  spent 474 → 1 ms in the backend for the bare include. Function template
  instantiation stayed at 308 → 309 ms. Matrix–scalar dispatch was among
  the longest instantiations. The object was 336 bytes in both revisions.
  Clang had already discarded the unused code by the end of optimization.
- For the fixed preprocessing file, Clang backend time fell from 2,914 to
  1,388 ms even as function template instantiation rose from 286 to 432 ms.
  The compile still parses the color headers. Keeping the heavy dispatch
  out of generated code accounts for the observed reduction.

The arithmetic header retains the `mat.h` and `reduce.h` dependencies
and the existing operator templates. Applications that only store or
pass matrices can still include `mat.h` directly.

## Reproducing the comparison

Compare [07e5882](https://github.com/zihaomu/cvh/commit/07e5882f818b215831b3c9fb9ac6e80b27ad6857)
with [a093bcf](https://github.com/zihaomu/cvh/commit/a093bcfa89672236b08d7caf86724eb05bbed54e).
Each row measures a fresh, serial C++17 object compile with `-O3 -DNDEBUG`,
default optimization enabled, no PCH and compiler caching disabled. Use
the system C++ compiler and pin Linux to logical CPU 24. Include compiler
startup. Exclude linking, profiling and execution. In rounds 1 and 4 the
baseline runs first. In rounds 2 and 3 the candidate runs first. Shuffle
the eight cases once per round using Python's `random.Random(round - 1)`.
The raw CSV records the actual order.

From the repository root, prepare a scratch directory and both header sets.

```sh
work=build-compile-cost-release/reproduce
mkdir -p "$work"
for rev in 07e5882 a093bcf; do
    mkdir -p "$work/$rev"
    git archive "$rev" include | tar -xf - -C "$work/$rev"
done
```

For the first six cases, compile a single header and optionally a function
body. Use these sources in order before shuffling.

```cpp
#include <cvh/core/basic_op.h>
// basic uses just the include. For add or expr, append one of these lines.
void apply(const cvh::Mat& a,const cvh::Mat& b,cvh::Mat& c) { cvh::add(a,b,c); }
cvh::Mat apply(const cvh::Mat& a,const cvh::Mat& b) { return a+b; }
```

```cpp
#include <cvh/imgproc/cvtcolor.h>
// Append one line for swap, gray or runtime.
void apply(const cvh::Mat& a,cvh::Mat& c) { cvh::cvtColor(a,c,cvh::COLOR_BGR2RGB); }
void apply(const cvh::Mat& a,cvh::Mat& c) { cvh::cvtColor(a,c,cvh::COLOR_BGR2GRAY); }
void apply(const cvh::Mat& a,cvh::Mat& c,int code) { cvh::cvtColor(a,c,code); }
```

The final two cases compile [preprocess.cpp](../../preprocess.cpp) as
written and with this substitution. The volatile read keeps the code
dynamic while preserving exactly the same input and output.

```cpp
    volatile int code = vision::COLOR_BGR2RGB;
    vision::cvtColor(resized, rgb, code);
```

For each prepared source, set `src` to its path and `rev` to the revision.
Wrap the compile with [measure.py](../../measure.py)'s `measure(TIMER +
command, 1)` to collect wall milliseconds and maximum resident bytes.

```sh
inc="$work/$rev/include"
c++ -std=c++17 -O3 -DNDEBUG -DUSE_CVH -I"$inc" \
    -I"$inc/cvh/3rdparty/opencv_intrin" -Ibenchmark/deployment \
    -c "$src" -o "$work/op.o"
nm "$work/op.o" | grep -ic yuv
```

Count matching symbol lines as a code generation diagnostic. A zero count
cannot establish which ISA ran. Link each preprocessing object against
[main.cpp](../../main.cpp) compiled with the same headers, run the program
and check every byte against the host's [earlier reference](../2026-12-28-compile/README.md).
The two hosts have separate reference digests.

## Runtime checks and decision

**Keep [PR #35](https://github.com/zihaomu/cvh/pull/35) in draft.**
The compile results are for that candidate. The application outputs and
correctness checks passed, but the stable runtime checks failed on both
hosts. Every candidate time above 1.08× its paired baseline counts as a
miss. A same-binary control is reported separately. It cannot cancel a miss.

| Host | Suite | Comparisons | Candidate misses | Control misses | Cases missing all six pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 | Core | 4,296 | 562 | 501 | 0 |
| M5 | Imgproc | 1,224 | 166 | 79 | 0 |
| EPYC | Core | 4,296 | 245 | 139 | 13 |
| EPYC | Imgproc | 1,224 | 61 | 38 | 7 |

EPYC had two persistent losses in the general color dispatcher. U8
BGR→YUV took 29.0% longer and YUV→BGR took 33.7% longer by paired
median at 640×480. Both exceeded the threshold in every pair, and
neither had a control miss. Two nearest resize cases and three Gaussian
blur cases also missed all six pairs. The 13 Core cases cover reduction,
normalization, countNonZero, scaleAdd and reduceArgMin. This experiment
compares whole binaries. The timings alone cannot attribute the losses
to an algorithm, code placement or a specific header change.

The six swap and grayscale cases account for 36 comparisons per host.
EPYC had zero misses here and M5 had six. In particular, M5 BGR→gray U8
at 640×480 missed three times. A separate [grayscale run](apple-m5/gray.csv)
had zero misses at that size for BGR→gray with either buffer policy.
It recorded 11 misses across all 96 comparisons. The 56 direct Core
arithmetic cases had 37 misses on M5 and 14 on EPYC. U8 matrix addition
at 640×480 on EPYC missed three times. Its median ratio was 1.032.
None of these checks measures the latency of a compound MatExpr assignment.

### Verification and replay

- The focused 35-test set ran with optimization enabled and disabled on
  both hosts. The three-file ODR test also ran with `-Werror`. On M5,
  235 Core, 238 Imgproc and 48 OpenCV contract tests passed. The ODR
  executable passed AddressSanitizer and UndefinedBehaviorSanitizer.
- Use [attribution.py](../../../internal/attribution.py) with
  [the paired protocol](../../../readme.md#超限原因复核), both
  `internal` and `core_mat` drivers and native Release builds. Set
  `CVH_BUILD_BENCHMARKS=ON` and `CVH_ENABLE_OPTIMIZATION=ON`. Use
  `--cpu 24` on EPYC. Run the same baseline as A and C, the candidate
  as B, and all six orders. Each measurement uses one thread, two
  warmups, 20 iterations and five repeats. The runner validated inventory,
  checksums and routes and returned 1 for each suite on both hosts.
- Each runtime CSV retains the case, reported dispatch and note, checksum
  and all 18 medians in milliseconds. Compare B/A for `ab_misses` and
  C/A for `aa_misses` in each numbered round. The recorded dispatch
  and notes were unchanged between revisions. A generic public entry
  alone cannot establish an executed ISA. The `direct` rows select
  ADD, SUBTRACT, MULTIPLY and DIVIDE plus three-channel swaps and
  grayscale. All other rows still count in the table.
- For the standalone M5 check run `cvh_benchmark_cvtcolor_bgr2gray_header`
  with `--profile quick --warmup 2 --iters 20 --repeats 5` six times
  per revision in alternating order. Check all row identities and
  checksums. The CSV retains the public entry for each operation, shape
  and allocation policy. This is a different executable.

| Host | Paired times | Order, environment and input hashes |
| --- | --- | --- |
| M5 | [Runtime](apple-m5/runtime.csv) | [Core](apple-m5/core_mat-timing.json) · [Imgproc](apple-m5/internal-timing.json) |
| EPYC | [Runtime](epyc-9334/runtime.csv) | [Core](epyc-9334/core_mat-timing.json) · [Imgproc](epyc-9334/internal-timing.json) |

## Raw measurements

- Apple M5 [samples](apple-m5/samples.csv) and [metadata](apple-m5/meta.json)
- AMD EPYC 9334 [samples](epyc-9334/samples.csv) and [metadata](epyc-9334/meta.json)
