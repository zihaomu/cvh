# P12 · Adopting cvh in a C++ application

The [release checklist](p11-release.md) owns the publication decision.
Keep the 8% regression check and the frozen correctness and Pipeline checks.
Use independent consumers and record the cost of a dependency that is
already available to the application developer.

| Step | State | Exit criteria |
| --- | --- | --- |
| P12.1 · Deployment | [Complete · both hosts](../benchmark/deployment/results/2026-12-27/README.md) | Compare identical applications built with cvh, static OpenCV and shared OpenCV. Verify outputs, inspect actual runtime dependencies and count bundled libraries once. |
| P12.2 · Build and memory | [Complete · 36 samples](../benchmark/deployment/results/2026-12-27/README.md#inputs-and-raw-results) | Measure clean and incremental consumer builds, compiler peak memory and runtime peak memory. Keep repeated raw samples and build metadata. |
| P12.3 · Getting started | [Complete · M5 and EPYC](../README.md#quick-start) | Run the documented example from a checkout without OpenCV. Lead with integration, deployment trade-offs and a runnable example. |
| P12.4 · Object detection | [Complete · M5, EPYC and Linux ARM64](yolox.md) | Run a pinned YOLO model with optional ONNX Runtime, validate preprocessing, decode and suppress boxes, and save an annotated image. Keep the default build independent of both runtimes. |
| P12.5 · Compilation | [Complete · both hosts](../benchmark/deployment/results/2026-12-28-compile/README.md) | Rank public includes, trace the real preprocessing file, scale the consumer to 1/10/50 files with and without PCH, test narrower includes and time first integration from source. |
| P12.6 · Compile hotspots | [Candidate on hold · EPYC review](../benchmark/deployment/results/2026-12-28-hotspots/README.md) | Isolate basic_op.h instantiations and constant versus runtime cvtColor dispatch. Retain only measured improvements with unchanged APIs, scalar and optimized results, and ODR checks. |
| P12.9 · Isolated basic_op.h cost | [Merge approved · runtime follow-up open](#pr-38-merge-decision-and-follow-up) | Verify the GCC include-only reduction separately from real callers. Check Clang, correctness, ODR and runtime on both hosts. |

## P12.1 · Runtime payload

The macOS arm64 and Linux x86-64 checks packaged six working programs each. Both
OpenCV builds matched the complete cvh crop. On the linear resize path, 19,393 of 150,528 float inputs differed from cvh on M5 and 19,395 on EPYC. Each differed by one U8 level before scaling. Keep the byte comparison and the numerical contract separate.
[Deployment and output digests](../benchmark/deployment/results/2026-12-27/apple-m5/deployment.csv)
cover the same builds as the [timing samples](../benchmark/deployment/results/2026-12-27/apple-m5/samples.csv).
The [manifest](../benchmark/deployment/results/2026-12-27/apple-m5/manifest.json)
identifies each package. Static OpenCV reports `d48bf69f65` and the shared
build reports `d48bf69f65-dirty`. Both report 4.14.0 with Core and Imgproc.
The exact historical local change in the shared build is unknown.
The OpenCV outputs agree with each other on both workloads.

## P12.2 · Cost to build and run

Collect three rotations on each host, after the performance suites finish.
Validate exact target files and compiler settings, measure compiler and
runtime RSS independently and verify each application after relinking.
Keep the raw order alongside the medians. No threshold selects a winner.

The first macOS run stopped when Make 3.81 skipped an incremental
compilation. The copied source and object timestamps were 59 ms apart
within the same second. Wait 1.01 seconds before touching the source,
outside timing, and still require one compiler RSS record. Discard the
incomplete attempt.

Apple M5, Apple Clang 21, Release, three rounds. The [medians](../benchmark/deployment/results/2026-12-27/apple-m5/medians.csv)
show the preprocessing trade-off. cvh saved 54.3% of the payload relative
to static OpenCV. The full consumer build took 4.05 s versus 0.86 s.
Incremental builds of the preprocessing file took 3.68 s versus 0.54 s.

On [EPYC](../benchmark/deployment/results/2026-12-27/epyc-9334/medians.csv),
the same program saved 94.2% versus static OpenCV and took 4.47 s versus
1.39 s for a full build. Runtime peak RSS was 10 MiB versus 11 MiB.
These measurements exclude the cost of building OpenCV.

## P12.3 · Quick start

Run the first README commands on a checkout without any optional dependency.
The Mat consumer must print `parent=90 copy=20`. Then build all three examples
and check `mat`, `image` and `model_input` from the same build directory.
Both M5 and EPYC printed the documented output and passed 3/3. The
[external archive tests](p11-release.md#external-consumer-retest) also
verified which headers the compiler used and which libraries the programs loaded.

## P12.4 · Detection

The [YOLOX-Nano example](yolox.md) runs independently of the classifier.
On M5 and EPYC, switching optimization on and off produced identical
annotated PNGs on each host. Both detected the same three objects with
the same box coordinates. The detector uses cvh resize and writes planar
BGR values into the runtime tensor. No model files ship with the headers.

The [first ARM64 check](https://github.com/zihaomu/cvh/actions/runs/52115975374)
reproduced all three boxes. Its missing-image test exposed a platform
difference in file equivalence checks. Validate input availability before
testing aliases and preserve an existing PNG on both missing-input paths.

The [fixed Linux ARM64 job](https://github.com/zihaomu/cvh/actions/runs/52116409826)
passed on the hosted runner. Both modes produced the same three detections
as the M5. The additional SqueezeNet and recorded camera checks also passed.
Hosted ARM64 is a compatibility check. Edge device timing remains separate.

The [OpenCV migration check](yolox.md#switching-from-opencv) reused the
same decoded frame, model and postprocessing. A one-level resize difference
changed one reported box edge by one pixel on M5 and four pixels on EPYC.

## P12.5 · Compilation

Use Release and the existing preprocessing workload. Keep timings without
instrumentation separate from Clang traces. Include PCH creation in a full
build and check actual compiler invocations on edit and no-op builds.
Record source preparation separately from the cost with a prebuilt SDK.
Check complete outputs before accepting a change. Preserve the public
header and ODR contracts.

### Public includes and compiler trace

[68 public includes on M5](../benchmark/deployment/results/2026-12-28-compile/apple-m5/ranking.csv)
and [the same 68 on EPYC](../benchmark/deployment/results/2026-12-28-compile/epyc-9334/ranking.csv)
were compiled three times each at `a67171d`. The umbrella header took
1.88 s on M5 and 6.57 s on EPYC, compared with 0.24 s and 0.40 s for
`cvh/core/mat.h`. The [Clang trace](../benchmark/deployment/results/2026-12-28-compile/apple-m5/phases.csv)
of the real preprocessing source put about 80% of compiler time in the
back end. The largest recorded `OptFunction` event in each run involved
a YUV conversion despite the application requesting only BGR to RGB.
This records compiler work. It does not show which kernel ran at runtime.

### Consumer measurements

The [scale runner](../benchmark/deployment/README.md#build-size-and-precompiled-headers)
checks exact compiler counts, PCH reuse and outputs for 1, 10 and 50 files.
The [first-use runner](../benchmark/deployment/README.md#first-use-from-source)
separates application builds from SDK preparation and verifies the
untouched two-file benchmark against the downloaded cvh archive.

The [96 scale builds](../benchmark/deployment/results/2026-12-28-compile/README.md#editing-application-code)
showed that limiting the operator headers to the file using them saved
50.6% on M5 and 64.3% on EPYC for 50 files. A private PCH with the same
headers in all files saved 40.6% and 53.0% respectively. No project-wide
PCH is enabled. The [color control](../benchmark/deployment/README.md#isolating-the-color-conversion-call)
also separated header inclusion from the cost of compiling the generic
call. All three variants reproduced each host's full tensor.

### Include changes

Pipeline operations use two interpolation constants. Including Imgproc's
common implementation also pulled in Core array functions. Share the
existing interpolation enums in a small header, keeping names and values.
The image and preview examples now include the APIs they call directly.
Applications relying on unrelated declarations through the Pipeline header
should include those operations explicitly.

| File | M5 before → after, ms | EPYC before → after, ms |
| --- | ---: | ---: |
| Pipeline operations | 535 → 307 | 961 → 240 |
| Pipeline | 501 → 416 | 1,055 → 859 |
| Model input recipe | 507 → 387 | 1,062 → 866 |
| Image example | 7,068 → 5,911 | 20,274 → 14,864 |
| Preview example | 3,381 → 1,628 | 8,867 → 2,969 |
| Model input example | 1,459 → 1,264 | 3,364 → 3,162 |

Compare [M5](../benchmark/deployment/results/2026-12-28-compile/apple-m5/includes.csv)
and [EPYC](../benchmark/deployment/results/2026-12-28-compile/epyc-9334/includes.csv)
using `a67171d` and this change. Compile header-only sources as in the
ranking and examples as individual translation units. Use `-MMD -MF entry.d`
in both builds to count include dependencies. Alternate before/after,
after/before, before/after. The table shows medians without linking.
Compare each pair within this experiment. The earlier ranking ran under
different load and without dependency output. Both Linux optimization
settings passed the three example tests with the same two PNGs as before.

### Source integration

The original two-file application reached its first successful output in
5.76 s with cvh and 122.80 s with static OpenCV on [M5](../benchmark/deployment/results/2026-12-28-compile/apple-m5/first-use.csv).
The [EPYC measurements](../benchmark/deployment/results/2026-12-28-compile/epyc-9334/first-use.csv)
were 4.79 s and 191.33 s. These are medians of three totals starting from
local archives. Building OpenCV Core and Imgproc from source accounted
for most of the difference. Use the [prebuilt comparison](../benchmark/deployment/results/2026-12-27/README.md)
for an application with the SDK already available.

## P12.6 · Compile hotspots

[PR #35](https://github.com/zihaomu/cvh/pull/35) compares `a093bcf` with
`07e5882`. The [paired builds](../benchmark/deployment/results/2026-12-28-hotspots/README.md)
measure compiler wall time and peak RSS separately from compiler diagnostics.
GCC include-only time fell from 5.01 s to 1.52 s. Fixed-code preprocessing
fell from 3.64 s to 2.06 s on M5 and from 3.52 s to 3.31 s on EPYC.
The 32 tensor outputs matched the corresponding host's reference.

Keep the product change separate pending review of 13 EPYC Core and seven Imgproc
cases exceeding the 8% limit in all six rounds. The two YUV directions
pass through the general color dispatcher. Preserve the candidate and
test placement effects without modifying unrelated kernels.

### Constant color conversions

The candidate uses a three-way switch to select BGR/RGB exchange,
three-channel grayscale or the general dispatcher before alias handling.
It keeps the U8 and F32 kernels and their dispatch checks. The new test compares
constant and runtime calls on strided inputs, including in-place conversion. An initial split
between packed and multi-plane conversions still emitted YUV routines for
a constant BGR-to-RGB call on Clang and was discarded.

### Matrix expressions

The include-only object retained virtual tables for expression operations,
which also pulled arithmetic kernels into GCC optimization. Declaring the
existing inline virtuals at the class definition and constructing each
stateless operation on first use removes that work. Neither change in
isolation solved the problem. Keep one identity per operation across
source files, including during static destruction.

The candidate binds arithmetic functions once in the first MatOp constructor.
This preserves compound assignment for a file that includes only mat.h
and receives an expression from another file. Each such assignment now
uses an indirect call after evaluating the right-hand side. The ODR test
covers both header combinations and late evaluation. Both optimized and
scalar builds passed the 35 focused tests on M5 and EPYC.

## P12.9 · Isolated basic_op.h cost

Compare the Core portion of [#35](https://github.com/zihaomu/cvh/pull/35)
against `6b2da53`. Keep the main versions of all image operations and
reduction kernels. Measure the bare header, direct arithmetic, a matrix
expression and an application separately in four paired Release builds
per host. The earlier 70% figure concerns the GCC bare include only.

Check both optimization modes, cross-file operation identity, evaluation
at process shutdown, aliased compound assignments and OpenCV output.
Check the generated code and runtime of direct arithmetic and MatExpr,
including the four compound assignments. Retain all 8% observations
and the full Core suite. This change makes no operator speed claim.

Independent review of `044004a` found inline non-pure virtual methods
without definitions in a mat.h-only file. Successful linking did not
establish the C++17 one-definition rule. Stop that trial and repeat the
measurements after making the definitions visible. Include composed
expressions in the supplemental runtime probe.

Make every non-pure virtual definition visible from mat.h. The same
private table now supplies expression composition as well as arithmetic.
Use qualified calls to the base functions from the mat.h-only file.
Test composition separately for all four arithmetic operations.

The independent review of `ce020d1` cleared the ODR finding.
Both hosts passed the expression and differential tests. GCC
include-only time decreased by 69.7% and direct addition by 48.0%.
The preprocessing translation unit was essentially unchanged on GCC.
In the EPYC runtime checks, F32 `value *= a + b` at 640×480 missed
12/12 comparisons. The multiplication dispatcher retained its
normalized instructions. At four matched addresses, 640×480
ratios were 1.014–1.023 and 32×32 ratios were 1.111–1.129.

### PR 38 merge decision and follow-up

On 2026-12-29 the maintainer approved [#38](https://github.com/zihaomu/cvh/pull/38)
for main with the measured runtime costs. This supersedes the draft
recommendation in the [original review](../benchmark/deployment/results/2026-12-29-basic-op/README.md).
The exception applies only to the isolated compile-time change.
The 8% checks, recorded failures and release requirements remain in force.
The decision leaves #35 and #37 separate.

Resume on EPYC 9334, GCC 13.3, CPU 24, one thread. Compare the
`6b2da53` baseline with the tested `ce020d1` headers using the
[archived consumers and sampling procedure](../benchmark/deployment/results/2026-12-29-basic-op/README.md#reproduce).

- [ ] Recheck F32 `value *= a + b`. At 32×32 it cost about 56 ns
  more per call in the default builds. Even with the multiplier at
  identical addresses, 19/24 pairs exceeded 8%. Separate expression
  evaluation, temporary allocation and dispatch costs before assigning a cause.
- [ ] Repeat 640×480 with the default and controlled links.
  Default calls cost about 12 µs more. Matching the dispatcher address
  reduced the misses to 1/24. Retain the same-binary controls.
- [ ] Repeat the full EPYC Core suite. In the only EPYC series, 74 of
  78 comparisons across the 13 earlier cases exceeded 8%. In the full
  suite, prioritize 1080p U8 mixChannels,
  F32 row min/max and U8 reduceArgMin. Verify the cause on this revision
  before changing any kernel.
