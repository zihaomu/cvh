# How long does cvh take to compile?

**Choose the comparison that matches your project.** A new project can use
cvh straight from a source archive. An application with prebuilt OpenCV
avoids compiling its kernels on each edit. With cvh, include only the APIs a
file uses and keep heavy image operations in a small number of source files.

## First successful run

A C++17 application resizes a generated 1080p BGR image to 224×224, swaps
to RGB and writes a normalized float32 NCHW tensor. Starting from a local
source archive, time unpacking, configuring, building and running that
[two-file application](../../preprocess.cpp). Two build jobs, Release,
three fresh extractions per backend. Times are seconds. Each column is
a median, so the columns need not sum to the median of complete runs.

| Host | Backend | Unpack | Configure SDK | Build SDK | Configure app | Build app | First run | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 | cvh | 0.24 | — | — | 0.38 | 4.58 | 0.51 | **5.76** |
| M5 | Static OpenCV | 1.55 | 33.69 | 83.69 | 0.31 | 0.73 | 1.27 | **122.80** |
| EPYC | cvh | 0.23 | — | — | 0.81 | 3.72 | 0.024 | **4.79** |
| EPYC | Static OpenCV | 0.97 | 11.77 | 177.23 | 0.35 | 0.85 | 0.014 | **191.33** |

The SDK step builds only OpenCV Core, Imgproc and their dependencies.
The application links from that tree. A developer with installed OpenCV
can skip that step. See the [prebuilt two-file baseline](../2026-12-27/README.md)
for that case. First run includes process startup and output. The high
variance on macOS limits interpretation of startup time.

[Reproduce from source](../../README.md#first-use-from-source) with
[cvh a67171d](https://github.com/zihaomu/cvh/commit/a67171d7d462486376c452c146339c863d014918)
and [OpenCV d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
The full GitHub archives were 25,269,227 and 96,286,400 bytes.
One macOS download took 9.27 and 18.19 s respectively. Transfer depends
on the network and is excluded from both medians. Both hosts used the
same archives. Hashes and configuration options are in the manifests.

## Editing application code

[Scale experiment](../../README.md#build-size-and-precompiled-headers)
at [53091b4](https://github.com/zihaomu/cvh/commit/53091b49bc57d10c9468b5c1bba3c35fdd0c468b).
One source file contains both main and the transform. The other 0, 9 or
49 files each check the frame size before processing. Only one file
uses the heavy operators. A prebuilt static OpenCV SDK and cvh use the
same arrangement. Serial Release builds include linking. Times are medians
of three runs, in seconds. The memory column is peak compiler RSS in
MiB for a full build.

- **Plain** includes the image operation headers in all files.
- **PCH** precompiles those headers privately. Full builds pay to create
  the PCH. Edits reuse it.
- **Narrow** includes only the matrix header in the light files. PCH is off.

“Active” recompiles the transform file. “Light” recompiles a single
frame check. The runner touches one source to force the same compilation
work while keeping the inputs fixed. “No-op” reruns the build tool and
checks that the PCH, objects and executable have unchanged timestamps.
Changing a shared header can cause more recompilation than either edit.

With 50 files, narrow includes cut full cvh build time by 50.6% on M5
and 64.3% on EPYC relative to plain. Using PCH with shared operation
headers saved 40.6% and 53.0%. Editing the transform still cost 3.74 s
and 2.90 s with PCH. With a single file, M5 full-build times overlapped
across runs and EPYC took 38.7% longer with PCH. These measurements
support starting with narrow includes and measuring PCH on the consuming
target. We did not combine the two changes in this experiment.

### Apple M5

| Files | Backend | Headers | Full | Active | Light | No-op | Compiler MiB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | cvh | Plain | 4.14 | 3.82 | — | 0.09 | 326.6 |
| 1 | cvh | PCH | 4.03 | 3.57 | — | 0.12 | 287.9 |
| 1 | Static OpenCV | Plain | 0.56 | 0.55 | — | 0.08 | 133.1 |
| 1 | Static OpenCV | PCH | 0.79 | 0.27 | — | 0.09 | 160.1 |
| 10 | cvh | Plain | 10.03 | 3.93 | 0.85 | 0.13 | 330.3 |
| 10 | cvh | PCH | 7.58 | 3.57 | 0.59 | 0.14 | 289.2 |
| 10 | cvh | Narrow | 6.34 | 3.95 | 0.48 | 0.12 | 326.8 |
| 10 | Static OpenCV | Plain | 3.70 | 0.70 | 0.58 | 0.12 | 133.5 |
| 10 | Static OpenCV | PCH | 1.45 | 0.28 | 0.29 | 0.14 | 161.0 |
| 10 | Static OpenCV | Narrow | 3.24 | 0.61 | 0.50 | 0.13 | 133.3 |
| 50 | cvh | Plain | 36.01 | 4.19 | 1.07 | 0.34 | 328.2 |
| 50 | cvh | PCH | 21.40 | 3.74 | 0.76 | 0.38 | 291.2 |
| 50 | cvh | Narrow | 17.79 | 3.97 | 0.69 | 0.32 | 328.6 |
| 50 | Static OpenCV | Plain | 18.12 | 0.67 | 0.77 | 0.33 | 133.8 |
| 50 | Static OpenCV | PCH | 4.74 | 0.37 | 0.50 | 0.35 | 159.8 |
| 50 | Static OpenCV | Narrow | 15.17 | 0.64 | 0.69 | 0.29 | 134.7 |

### EPYC 9334

| Files | Backend | Headers | Full | Active | Light | No-op | Compiler MiB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | cvh | Plain | 3.73 | 3.75 | — | 0.14 | 395.2 |
| 1 | cvh | PCH | 5.18 | 2.93 | — | 0.14 | 362.8 |
| 1 | Static OpenCV | Plain | 0.91 | 0.91 | — | 0.13 | 143.0 |
| 1 | Static OpenCV | PCH | 2.03 | 0.46 | — | 0.13 | 243.1 |
| 10 | cvh | Plain | 15.35 | 3.72 | 1.51 | 0.15 | 396.0 |
| 10 | cvh | PCH | 9.98 | 2.90 | 0.73 | 0.14 | 370.5 |
| 10 | cvh | Narrow | 7.49 | 3.73 | 0.62 | 0.15 | 396.0 |
| 10 | Static OpenCV | Plain | 5.83 | 0.90 | 0.89 | 0.14 | 144.0 |
| 10 | Static OpenCV | PCH | 2.95 | 0.47 | 0.44 | 0.13 | 244.1 |
| 10 | Static OpenCV | Narrow | 4.13 | 0.91 | 0.70 | 0.14 | 144.0 |
| 50 | cvh | Plain | 66.99 | 3.75 | 1.57 | 0.23 | 396.0 |
| 50 | cvh | PCH | 31.46 | 2.90 | 0.74 | 0.14 | 362.7 |
| 50 | cvh | Narrow | 23.93 | 3.77 | 0.66 | 0.19 | 396.0 |
| 50 | Static OpenCV | Plain | 27.88 | 0.93 | 0.93 | 0.20 | 145.0 |
| 50 | Static OpenCV | PCH | 7.20 | 0.49 | 0.45 | 0.14 | 244.1 |
| 50 | Static OpenCV | Narrow | 18.64 | 0.96 | 0.75 | 0.19 | 145.0 |

## What the compiler spends time on

Each [public include](../../README.md#compilation-experiments) at
`a67171d` was compiled alone three times without an operator call.
For a matrix-only file the M5 medians were 0.237 s for `cvh/core/mat.h`
and 1.876 s for `cvh/cvh.h`. On EPYC they were 0.398 and 6.571 s.
The two umbrella entry points, Imgproc, GEMM, squared box filtering
and basic operations formed the six highest rows on both hosts.

Three separately instrumented Apple Clang 21 runs of `preprocess.cpp`
had a median compiler time of 3,339 ms. The [trace counters](apple-m5/phases.csv)
put 676 ms in the front end and 2,660 ms in the back end. Selected
inclusive medians were 72 ms parsing classes, 140 ms parsing function
definitions, 121 ms instantiating classes, 276 ms instantiating functions,
1,427 ms in the optimizer and 1,232 ms in code generation passes.
These counters overlap. PCH can save repeated front-end work while
optimization and code generation still run on each edit.

Even the BGR-to-RGB call brought YUV functions into the compiler's
optimization passes. The [color control](../../README.md#isolating-the-color-conversion-call)
compared the original with writing reversed channels directly into the
planar tensor. Across the three variants, operation-file compilation
fell from 3.87 to 1.27 to 1.16 s on M5 and 3.51 to 2.67 to 2.17 s on EPYC.
Dropping the unused include is the final step. All bytes matched on
each host. This result applies to one fixed tensor recipe.

The [include changes](../../../../doc/p12-adoption.md#include-changes)
removed the Core array implementation from the Pipeline interpolation
dependency and replaced the umbrella in the image and preview examples.
The model input example compiled 13% faster on M5 and 6% faster on EPYC.
The deployment baseline still calls the original public operations.

## Evidence and limits

| Data | Apple M5 · macOS arm64 | EPYC 9334 · Linux x86-64 |
| --- | --- | --- |
| Header-only compile | [Ranking](apple-m5/ranking.csv) · [Samples](apple-m5/headers.csv) · [Metadata](apple-m5/headers.json) | [Ranking](epyc-9334/ranking.csv) · [Samples](epyc-9334/headers.csv) · [Metadata](epyc-9334/headers.json) |
| Include and packing controls | [Includes](apple-m5/includes.csv) · [Packing](apple-m5/color.csv) | [Includes](epyc-9334/includes.csv) · [Packing](epyc-9334/color.csv) |
| Scale and PCH | [48 builds](apple-m5/scale.csv) · [Metadata](apple-m5/scale.json) | [48 builds](epyc-9334/scale.csv) · [Metadata](epyc-9334/scale.json) |
| First use | [Stages](apple-m5/first-use.csv) · [Metadata](apple-m5/first-use.json) | [Stages](epyc-9334/first-use.csv) · [Metadata](epyc-9334/first-use.json) |

Each backend reproduced its full output across builds. Against OpenCV,
19,393 of 150,528 cvh values differed on M5 and 19,395 on EPYC, each by
one U8 level before division by 255. This is the existing linear resize
contract. Model output can [still change](../../../../doc/yolox.md#switching-from-opencv).

These are measurements of one consumer shape with warm filesystem caches
allowed. The scale build uses Unix Makefiles and no compiler cache.
OpenCV options for a fresh build can differ from the prebuilt SDK.
EPYC used GCC 13.3 package 24.04.2, updated from 24.04.1 in the earlier
study. Header ranking used CPU 24, source integration used 24–25, the
include and scale tests used 48 and the color control used 50. Some
independent jobs overlapped on separate cores. Compare like configurations
within a table. The samples do not establish a universal project size
at which precompilation pays off.
