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
| P12.6 · Compile hotspots | [Draft · Core and resize findings remain](../benchmark/deployment/results/2026-12-28-gcc-inlining/README.md#runtime-checks) | Isolate basic_op.h instantiations and constant versus runtime cvtColor dispatch. Retain only measured improvements with unchanged APIs, scalar and optimized results, and ODR checks. |
| P12.7 · GCC inlining | [Five persistent losses resolved · overall gate open](../benchmark/deployment/results/2026-12-28-gcc-inlining/README.md) | Recover the two interleaved U8 YUV and three F32 Gaussian paths under GCC while keeping the P12.6 compile savings. Compare generated calls, paired runtimes and consumer builds. |
| P12.8.1 · Resize | [Repeat complete · no waiver](../benchmark/deployment/results/2026-12-29-pr35/README.md) | Check both F32 C1 nearest paths, compare instructions and isolate placement. |
| P12.8.2 · Core | [Complete · one persistent loss](../benchmark/deployment/results/2026-12-29-pr35/core.md) | Recheck all 13 prior six-round losses, retaining the full Core suite and same-binary controls. |
| P12.8.3 · Repairs | [Trials complete · #37 held for F32 losses](../benchmark/deployment/results/2026-12-29-pr35/repairs.md) | Keep only minimal measured fixes that preserve correctness and compile savings. |
| P12.8.4 · Decision | [Blocked on both hosts · keep #35 in draft](../benchmark/deployment/results/2026-12-29-pr35/decision.md) | Review both hosts, CI and all outstanding findings independently before deciding on #35. |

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

The [EPYC follow-up](../benchmark/deployment/results/2026-12-28-hotspots-layout/README.md)
recorded 24/24 misses for each interleaved YUV direction and three F32
Gaussian cases across four placements. Separate builds reproduced four
losses with the color change alone and five with the Core change alone.
P12.7 revisited these five cases. P12.8 rechecked the 13 Core findings.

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

### P12.8.3 isolated experiment · U8 row indices

Keep this patch separate from the compilation changes. For first
indices on U8 rows, compute the extreme with the existing vector
reduction and find its first byte with a bounded search. A nonempty
U8 row always contains that exact byte. The SIMD path requires at
least one vector. Short rows fall back as before. Last-index ties,
other depths and the scalar implementation retain their algorithms.

The additional test covers both extrema, both tie rules, offset ROIs,
tails and forced dispatch. This experiment is a draft. In six paired
ROI rounds against 07e5882, the 16 U8 first-index cases had elapsed
time ratios of 0.181–0.716 on M5 and 0.070–0.765 on EPYC by median.
The EPYC last maximum on descending rows reached 1.198 and some F32
cases also exceeded 1.08. Keep all failures in the parent review.
Do not promote the change based on the first-index timings alone.

The [independent review](https://github.com/zihaomu/cvh/blob/da73d54/benchmark/deployment/results/2026-12-29-pr35/roi.md)
corrected the two range endpoints above. The maintained upstream test
now includes 65 and 1921 columns alongside the original 13. The ROI
test also checks the actual dispatch tags for both extrema.

## P12.7 · GCC inlining

The x86 YUV transform now takes its conversion function as a C++17
template argument. The F32 5×5 Gaussian vertical pass takes an absolute
column index in float elements, removing the capture of the loop offset.
Both changes reuse the existing vector code and scalar tails.

GCC 13.3 inlined the two transforms and the vertical accumulation in
four Release builds with different combinations of the P12.6 changes.
The smaller pack helper still varies. Two trials forcing inlining with
and without pack gave initial YUV decode time ratios of 1.003 and 1.007
relative to the original build. The standard version gave 1.009.

[Paired validation](../benchmark/deployment/results/2026-12-28-gcc-inlining/README.md)
of `290c6ef` recorded 2/30 EPYC misses for the five cases at the original
link and 5/120 across four relative positions. No case missed all six
original pairs or all 24 layout pairs among those five. The positional
diagnostic matched actual address movements because identical padding
gave different coverage. GCC bare include and fixed BGR to RGB times
were 1.52 s and 2.62 s, compared with 1.53 s and 2.61 s in P12.6.
Keep #35 in draft. Two F32 C1 resize cases missed all six original
pairs, and this Imgproc change did not re-evaluate the Core findings.

## P12.8 · Review of PR #35

Compare the product in `1125fa8` against `07e5882` (same headers as
`6b2da53`). Keep the original 8% checks, controls and all measured
positions. Reuse the P12.7 Imgproc series where the binaries match.
Separate evidence for code generation, placement and timing variation.
Keep release approval separate from the [product review](../benchmark/readme.md#性能优化的合入裁决).

The two F32 nearest cases used identical normalized instructions.
Exchanging the function positions reversed both losses. A matched-pair
outlier kept nearest exact open in the first series.

The first EPYC Core series reproduced three normalize losses six times
and one reduceArgMin loss five times. Test cached strides and lane index
selection separately in isolated builds. Of the 716 cases only the
1920×1080 U8 reduceArgMin row missed all 24 EPYC layout pairs.
The M5 inRange loop retained the same instruction bytes. Its loss
reversed when the function positions were exchanged.

The second set of 180 resize samples also reversed the slowdowns.
Control outliers prevented a clean matched check. Both hosts returned
`block` for the unchanged draft in the strict Imgproc review.

Neither cached strides nor a conditional index assignment recovered
the U8 1920×1080 row. Reject both. A vector comparison against the
running row result helped dense large inputs but regressed descending
rows. Three further screens exposed slow paths with descending or
constant input. Keep these six trials out of product headers.

The smaller first-index search in #37 recovered the U8 row in all
36 pairs across both hosts and all three sizes. It also changed
the generated F32 row min/max loops. The four 1920×1080 F32 cases
missed every EPYC pair. Keep [#37](https://github.com/zihaomu/cvh/pull/37) separate from
#35. The repeated ROI series against #35 also found a slower U8
last maximum and F32 first maximum. All 50 differential checks
passed on each host. The measured compile savings survived.

The strict review found at least one miss for 12 of 17 M5 targets
and 13 of 17 EPYC targets across the measured links. No default
target median exceeded 1.08. The two EPYC F32 Resize cases still
missed all 12 original and repeat pairs. Independent static review
found no code blocker. Keep #35 in draft and preserve the separate
evidence for both decisions. Neither patch is approved for release.

Independent replay confirmed both holds. The
[ROI table](../benchmark/deployment/results/2026-12-29-pr35/roi.md)
corrects four double-rounded figures. Counts and decisions are unchanged.
