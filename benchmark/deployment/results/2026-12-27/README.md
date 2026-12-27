# What a C++ application ships · 2026-12-27

[cvh 2f6cc09](https://github.com/zihaomu/cvh/commit/2f6cc09d86688aecc17548ba6914e646c398c604)
and OpenCV 4.14.0-pre. A smaller standalone program came with a higher
build cost for the resize workload. Both applications use two translation
units, C++17, Release, one thread and a deterministic 1920×1080 BGR input.
Run the [benchmark](../../README.md) against prebuilt OpenCV Core and Imgproc.

## Results

**Crop** clones a strided 1600×900 ROI. **Preprocess** uses bilinear resize,
BGR to RGB and a common loop to write 224×224 NCHW float data divided by 255.
Neither workload links an inference runtime or reads a model. File sizes
are KiB, build times are seconds and peak resident memory is MiB.

| Host | App | Dependency | Executable | Shipped | Full build | Incremental | Compiler peak | Incremental peak | Runtime peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M5 | crop | cvh | 76.6 | 76.6 | 0.933 | 0.557 | 123.6 | 123.6 | 11.8 |
| Apple M5 | crop | Static OpenCV | 559.3 | 559.3 | 0.843 | 0.498 | 128.4 | 126.1 | 15.9 |
| Apple M5 | crop | Shared OpenCV | 33.6 | 3,031.5 | 0.785 | 0.481 | 128.5 | 126.1 | 12.7 |
| Apple M5 | preprocess | cvh | 625.2 | 625.2 | 4.046 | 3.682 | 329.1 | 327.1 | 8.6 |
| Apple M5 | preprocess | Static OpenCV | 1,368.4 | 1,368.4 | 0.856 | 0.544 | 132.6 | 132.6 | 13.0 |
| Apple M5 | preprocess | Shared OpenCV | 33.9 | 6,661.1 | 0.825 | 0.504 | 132.3 | 132.5 | 10.4 |
| EPYC 9334 | crop | cvh | 104.1 | 104.1 | 2.220 | 1.446 | 156.0 | 156.0 | 13.0 |
| EPYC 9334 | crop | Static OpenCV | 748.9 | 748.9 | 1.308 | 0.772 | 138.0 | 137.0 | 14.0 |
| EPYC 9334 | crop | Shared OpenCV | 16.3 | 5,540.3 | 1.271 | 0.733 | 138.0 | 137.0 | 15.0 |
| EPYC 9334 | preprocess | cvh | 161.4 | 161.4 | 4.473 | 3.692 | 394.9 | 395.0 | 10.0 |
| EPYC 9334 | preprocess | Static OpenCV | 2,771.5 | 2,771.5 | 1.391 | 0.842 | 143.0 | 143.0 | 11.0 |
| EPYC 9334 | preprocess | Shared OpenCV | 16.5 | 14,196.1 | 1.298 | 0.762 | 143.0 | 143.0 | 13.0 |

The full and incremental build columns are medians of three serial builds.
Full recompiles both source files. Incremental recompiles the operation
file. Both include relinking and the shared-library copy check. Compiler
peak is the maximum RSS of a single compiler invocation per sample.
Runtime RSS includes input creation, one transform and output. It is a
process measurement, so differences should not be interpreted as exact
temporary image allocation sizes.

The shared program alone is the smallest where the host already has a
compatible OpenCV runtime. A fresh deployment must also carry each
required OpenCV library once. We assume the operating system supplies the
system libraries listed in each manifest, including zlib where used on
Linux. No separate debug information, headers, model or inference runtime
is charged to the deployment. Use measurements on the intended target
when choosing a build configuration.

## Output differences

All six crop programs wrote the same 4,320,000 bytes. Static and shared
OpenCV agreed on the entire 602,112-byte model input on both machines.
Compared with that input, 19,393 of 150,528 cvh values differed on M5,
and 19,395 differed on EPYC. The largest difference was one U8 level
before division by 255. The two cvh results differed from one another at
six positions by one level. Each rebuild reproduced its own output exactly.
The existing U8 linear resize contract allows this difference. It does
not guarantee identical inference results.

To repeat the cross-host check, save stdout from each
`cvh/bin/preprocess/preprocess` as a binary file. Match the corresponding
`output_sha256` in the CSV before comparing the 150,528 little-endian
float32 elements. The [detector check](../../../../doc/yolox.md)
uses a different model input and verifies the packing of a common resize.

## Inputs and raw results

| Host | Deployment | Builds and memory | Build and file identities |
| --- | --- | --- | --- |
| Apple M5 · Apple Clang 21 | [Bytes and checksums](apple-m5/deployment.csv) | [18 samples](apple-m5/samples.csv) · [Medians](apple-m5/medians.csv) | [Manifest](apple-m5/manifest.json) |
| EPYC 9334 · GCC 13.3 | [Bytes and checksums](epyc-9334/deployment.csv) | [18 samples](epyc-9334/samples.csv) · [Medians](epyc-9334/medians.csv) | [Manifest](epyc-9334/manifest.json) |

The cvh header tree and consumer inputs had matching digests on both
hosts. The macOS OpenCV static build identifies `d48bf69f65`, and the
shared build identifies `d48bf69f65-dirty`. The historical shared build's
local changes cannot be established from its version string. The two
Linux builds used an export of [OpenCV d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
They report an unknown Git revision. The workspace records the export ID.
Both Linux packages used Release with IPP, OpenCL, LAPACK, ITT and ADE off.
The Linux consumer measurements were pinned to CPU 24. Neither host
added a post-link strip step or LTO. Compile and link flags, the operating
system and the modules included in the application all affect file size.
