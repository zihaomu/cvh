# cvh — Lightweight computer vision for C++. Just headers.

**OpenCV-style APIs, SIMD acceleration and fused AI preprocessing without an OpenCV binary dependency.**

Use cvh when your C++17 application needs image operations or model inputs
and you want to ship only the code you use. The compute library consists
of headers. OpenCV serves as the compatibility reference for a
[documented subset of operations](doc/opencv-core-imgproc-api-coverage.md).

[Download v0.1](https://github.com/zihaomu/cvh/releases/tag/v0.1) · [Quick start](#quick-start) · [Integration](#usage) · [Deployment](#deployment-footprint) · [Object detection](doc/yolox.md) · [Performance](#performance-vs-opencv) · [Docs](doc/README.md)

## Quick start

From the repository root, build and run the [Mat example](examples/mat.cpp)
with CMake 3.16+ and a C++17 compiler. No OpenCV, model or GUI is needed.

```sh
cmake -S examples -B build-quickstart -DCVH_SOURCE="$PWD" -DCMAKE_BUILD_TYPE=Release
cmake --build build-quickstart --config Release --target mat
(cd build-quickstart && ctest -C Release -V -R '^mat$')
```

Look for `parent=90 copy=20`. A view writes through to the original
matrix. A clone owns its pixels.

```cpp
#include <cvh/core/mat.h>

int main()
{
    cvh::Mat pixels({3, 4}, CV_8UC1);
    pixels = 20;
    auto view = pixels.colRange(1, 3);
    auto copy = view.clone();
    view.at<uchar>(1, 0) = 90;
    return pixels.at<uchar>(1, 1) == 90 && copy.at<uchar>(1, 0) == 20 ? 0 : 1;
}
```

For an existing CMake project, place the checkout in `third_party/cvh`
and add these lines after defining your application target.

```cmake
add_subdirectory(third_party/cvh)
target_link_libraries(app PRIVATE cvh::headers)
```

## Deployment footprint

How much would a small image preprocessor add to a fresh deployment?
We built the same two-file C++17 program with cvh, static OpenCV and
shared OpenCV. It resizes a 1080p BGR frame to 224×224, swaps to RGB
and writes a normalized float32 NCHW tensor.

| Host | Dependency | Shipped KiB | Full build, s | Runtime peak, MiB |
| --- | --- | ---: | ---: | ---: |
| Apple M5 | cvh | 625.2 | 4.05 | 8.6 |
| Apple M5 | Static OpenCV | 1,368.4 | 0.86 | 13.0 |
| Apple M5 | Shared OpenCV | 6,661.1 | 0.83 | 10.4 |
| EPYC 9334 | cvh | 161.4 | 4.47 | 10.0 |
| EPYC 9334 | Static OpenCV | 2,771.5 | 1.39 | 11.0 |
| EPYC 9334 | Shared OpenCV | 14,196.1 | 1.30 | 13.0 |

**The cvh program was 54% smaller on macOS and 94% smaller on Linux
than the static OpenCV program.** It also took longer to compile.
The shipped size includes the executable and required OpenCV libraries.
If your application already ships OpenCV, the shared version adds only
33.9 KiB or 16.5 KiB of executable code on these hosts.

Release · 2026-12-27 · prebuilt dependencies · one build job · three rounds.
No inference runtime, model or codecs are included. Linear resize differed
by up to one U8 level before scaling. In a separate [YOLOX comparison](doc/yolox.md#switching-from-opencv),
the same three objects were detected, with one box edge moving by up to
four pixels. Check your model inputs when migrating.
[Build and memory results](benchmark/deployment/results/2026-12-27/README.md)
include incremental builds, compiler RSS, a smaller ROI example, output
differences and reproduction steps.
The [compilation study](benchmark/deployment/results/2026-12-28-compile/README.md)
also measures setup from source and edits in 1, 10 and 50-file projects.

## Examples

| Task | Run or inspect | Extra dependencies |
| --- | --- | --- |
| Read and write PNG files, resize and find edges and contours | [Image processing](examples/image.cpp) | None |
| Turn an NV12 frame into an NCHW tensor | [Model input](examples/model_input.cpp) | None |
| Classify an image or replay a recorded camera frame | [SqueezeNet walkthrough](doc/p9-model-input.md) | ONNX Runtime and model |
| Detect objects and save an annotated PNG | [YOLOX-Nano walkthrough](doc/yolox.md) | ONNX Runtime and model |
| Display a preview | [Interactive window](examples/preview.cpp) | Platform window libraries |

Run the three dependency-free examples from the same build directory.

```sh
cmake --build build-quickstart --config Release --parallel 2
(cd build-quickstart && ctest -C Release --output-on-failure)
```

## AI preprocessing

Prepare an input recipe once, reuse its workspace across frames and
write into a caller-owned tensor. The [Pipeline contract](doc/pipeline-module-design.md)
covers color range, channel order, padding, layout and buffer lifetime.
The [classifier](examples/onnx_classifier.cpp) writes directly to ONNX
Runtime memory. [YOLOX](examples/onnx_yolox.cpp) uses top-left placement
and unscaled BGR. Verify the preprocessing required by **your** model.

## Performance vs OpenCV

**OpenCV time ÷ cvh time** · Higher favors cvh. At **2×**, cvh takes half the time.

| Selected operation and input | Cases | Apple M5 · macOS | EPYC 9334 · Linux |
| :--- | ---: | ---: | ---: |
| `Canny` · grayscale, 3×3, L1 | 4 | 5.31× | 6.75× |
| `warpAffine` · bilinear translation | 9 | 3.05× | 1.96× |
| `filter2D` · 3×3 cross kernel | 10 | 2.21× | 1.12× |
| `remap` · float and fixed-point maps | 8 | 1.87× | 0.90× |
| `warpPerspective` · bilinear, U8 C3 | 4 | 1.30× | 0.93× |
| `Sobel` · 3×3 horizontal derivative | 6 | 1.28× | 1.65× |
| `transpose` · U8 and F32 | 16 | 1.14× | 1.20× |
| `divide` · U8 and F32 | 16 | 1.08× | 0.54× |
| `resize` · bilinear and nearest | 10 | 0.78× | 0.73× |
| `cvtColor` · packed color and YUV | 17 | 0.79× | 0.43× |
| **All comparable cases** | 369 | **1.024×** | **0.820×** |

cvh was faster in **134 of 369** cases on Apple M5 and **109 of 369** on EPYC.
Each row includes all comparable variants for the selected operator.
The total includes the rest of the suite. Color conversion and division
remain significant gaps on EPYC.

**2026-12-29** · cvh `7106b4d` · OpenCV 4.14.0-pre · Release · one thread · Auto.
Each cell is the geometric mean of per-case median ratios from three runs.
Compare each column against the OpenCV build on that host.

**Latest performance report:** [Apple M5](benchmark/opencv_compare/results/2026-12-29-apple-m5-auto-opencv-upstream-performance.en.md) ·
[AMD EPYC 9334](benchmark/opencv_compare/results/2026-12-29-epyc-9334-auto-opencv-upstream-performance.en.md) ·
[Method, build settings and raw data](benchmark/opencv_compare/results/README.md#current-snapshot)

The [P10 results](doc/p10-performance.md) measure latency changes against
earlier cvh builds on the same two hosts.

## Status

[**cvh v0.1**](https://github.com/zihaomu/cvh/releases/tag/v0.1) uses
CMake package version `0.1.0`. See the [release notes](doc/release-notes-0.1.0.md)
for compatibility limits and [known performance issues](doc/p11-release.md#p116-publication-decision).

cvh (cv-header-only) is an independent project, unaffiliated with OpenCV.
It supports 123 Core and Imgproc operation families. Check the supported
types, overloads and border modes before migrating. Tests and benchmarks
are opt-in. GUI integration is optional.

## CMake Targets

The `cvh` CMake package exposes two public header-only targets:

| Target | Role | Behavior |
|---|---|---|
| `cvh::headers` | Compute target | Enables all validated OpenCV Universal Intrinsics and architecture-specific kernels by default, with runtime dispatch and scalar fallback. It has no compiled cvh library. |
| `cvh::highgui` | Optional display target | Inherits `cvh::headers` and provides header-only windows/event handling through AppKit, Win32, or X11. It links the corresponding system GUI libraries but does not build a cvh binary. |

New optimized paths enter `cvh::headers` only after correctness and benchmark acceptance; users do not select individual ISA implementations.

## Usage

Use a C++17 compiler. The [examples](examples/) cover matrices, image I/O
and model input. The [optional ONNX classifier](doc/p9-model-input.md) writes
directly into a CPU tensor allocated by ONNX Runtime.

### Install with CMake

From the source directory, run the following with CMake 3.16 or newer.

```bash
cmake -S . -B build-package -DCMAKE_INSTALL_PREFIX="$PWD/build-package/prefix"
cmake --install build-package
```

Configure your application with `CMAKE_PREFIX_PATH` pointing to that absolute
prefix. After creating the `app` target, add these lines.

```cmake
find_package(cvh 0.1.0 EXACT CONFIG REQUIRED)
target_link_libraries(app PRIVATE cvh::headers)
```

### Fetch a pinned revision

Use the v0.1 release tag in your own CMake project. For a commit pin,
replace the tag with its full Git commit ID.

```cmake
include(FetchContent)
FetchContent_Declare(cvh
  GIT_REPOSITORY https://github.com/zihaomu/cvh.git
  GIT_TAG v0.1)
FetchContent_MakeAvailable(cvh)
target_link_libraries(app PRIVATE cvh::headers)
```

### Include the headers directly

Add both `include/` and `include/cvh/3rdparty/opencv_intrin/` to the
compiler include path. The CMake target supplies both paths automatically.

```cpp
#include <cvh/core/mat.h>
#include <cvh/imgproc/resize.h>
```

### Keeping builds fast

Use `<cvh/cvh.h>` for convenience in a small program. In a larger project,
include `<cvh/core/mat.h>` where you only pass matrices around and keep
operator headers in the source files that call them. In our
[50-file build](benchmark/deployment/results/2026-12-28-compile/README.md#editing-application-code)
this cut full build time from 36.01 to 17.79 s on M5 and from 66.99 to
23.93 s on EPYC. Only one file needed resize and color conversion.

If many files use the same operations, try a private precompiled
header on your C++ target with CMake 3.16 or newer.

```cmake
target_precompile_headers(app PRIVATE
    <cvh/core/mat.h> <cvh/imgproc/cvtcolor.h> <cvh/imgproc/resize.h>)
```

Measure a clean build and an edit. Creating the PCH can cost more than it
saves for a single file. Keep normal includes so the sources also build
with precompilation disabled.

### CPU optimization and display

Validated CPU optimizations are enabled by default. Project builds can select
a fully scalar header configuration with `-DCVH_ENABLE_OPTIMIZATION=OFF`; the
exported `cvh::headers` target then propagates
`CVH_ENABLE_OPTIMIZATION=0`. ISA availability is detected internally.

Header-only HighGUI is opt-in and is intentionally not pulled into
`cvh/cvh.h`:

```cpp
#include <cvh/highgui/highgui.h>

cvh::namedWindow("preview");
cvh::imshow("preview", image);
cvh::waitKey(0);
cvh::destroyAllWindows();
```

```cmake
target_link_libraries(app PRIVATE cvh::highgui)
```

HighGUI supports `namedWindow`, `imshow`, `waitKey`,
`destroyWindow`, and `destroyAllWindows`. `imshow` currently accepts 2D
`CV_8U` images with 1, 3, or 4 channels. Window calls should stay on the
application UI thread. Direct-include users must link AppKit/CoreGraphics on
macOS, `user32`/`gdi32` on Windows, or X11 on Linux.

## Operator Status

Legend:

- **Supported:** implemented inline in headers and covered by the header-only test path.
- **Supported + fast path:** supported by `cvh::headers`, with validated OpenCV Universal Intrinsics or architecture-specific paths and scalar fallback.
- **WIP:** target API or historical implementation exists, but it is not yet accepted as part of the pure header-only contract.
- **Out of scope:** intentionally not promised by the pure header-only product.

| Module | API / operator | Status | Current header-only scope | Optimization path |
|---|---|---|---|---|
| `core` | `Mat`, `Scalar`, `Range`, `Point`, `Size`, type/channel macros | Supported | Core data model and OpenCV-style type helpers. | Same behavior as baseline. |
| `core` | `Mat::create`, `release`, `clone`, `copyTo`, `setTo`, `convertTo`, `reshape`, 2D ROI helpers | Supported | Covers common ownership, layout, continuous/non-contiguous, and conversion paths used by imgproc. | Same behavior as baseline. |
| `core` | `parallel_for_`, thread controls | Supported | Header-only serial and standard-thread runtime. | Same behavior as baseline. |
| `core` | `add`, `subtract`, `multiply`, `divide`, `compare`, `merge`, `split` | Supported | Header-only Mat-Mat/Mat-Scalar implementations with continuous and ROI coverage. | Universal Intrinsics cover eligible arithmetic paths, including U8 division. |
| `core` | `absdiff`, `bitwise_and/not/or/xor`, `inRange`, `min`, `max` | Supported | Mat/Mat and applicable Scalar overloads; raw-bit floating bitwise, optional bitwise masks, C1/C3/C4 and ROI coverage. | Includes a specialized U8 `inRange` path. |
| `core` | `scaleAdd`, `convertScaleAbs`, `convertFp16`, `sqrt`, `pow`, `exp`, `log`, `checkRange`, `patchNaNs` | Supported | FP32/FP64 math, OpenCV-compatible FP16 bit storage, range validation, and F32 NaN patching; continuous, ROI and supported in-place paths. | Inherits the scalar header baseline; representative math benchmark rows are established. |
| `core` | `norm`, `sum`, `mean`, `meanStdDev`, non-zero predicates, extrema, `reduce`, `reduceArgMin/Max`, `normalize` | Supported | C1/C3/C4 statistics, masks, ROI, N-D extrema, axis 0/1 reductions and norm/min-max normalization for the documented type subset. | Includes vector reductions and zero-prefix scans with scalar fallback. |
| `core` | `copyTo(mask)`, channel routing, `flip/flipND`, `rotate`, `repeat`, concat, `broadcast`, `swap`, `borderInterpolate` | Supported | Byte-preserving 2D/N-D layout operations with explicit alias handling and documented trailing-dimension broadcast rules. | Scalar header baseline; copy/layout benchmark rows are established. |
| `core` | `transpose`, `transposeND` | Supported | Header-only blocked transpose with continuous, ROI, C1/C3/C4 and non-square coverage. | Tiled transpose with specialized interleaved C3 kernels. |
| `core` | `gemm`, `gemm_pack_b` | Supported + fast path | FP32 activation with FP32/FP16 weights, 2D/broadcast NN and packed-B; INT8 scales remain limited to the existing NT path. | Eligible paths include Apple SME, NEON, AVX2 and Universal Intrinsics. |
| `core` | `softmax`, `silu`, `rmsnorm`, `rope` | Out of scope | Legacy declaration-only inference APIs were removed from the installed surface. | Not applicable. |
| `imgproc` | `resize` | Supported + fast path | `CV_8U` / `CV_32F`, `C1` / `C3` / `C4`, `INTER_NEAREST`, `INTER_NEAREST_EXACT`, `INTER_LINEAR`. | Includes U8 C3 bilinear downsizing at 0.75× on AVX2 and NEON. |
| `imgproc` | `cvtColor` | Supported + fast path | `CV_8U` / `CV_32F` common BGR/RGB/GRAY/BGRA/RGBA conversions; `CV_8U` YUV encode/decode families. | Includes AVX2 channel shuffles, vectorized BGR-to-YUV and YUV420 decoding. |
| `imgproc` | `threshold` | Supported + fast path | `CV_8U` / `CV_32F` fixed thresholds; `OTSU` / `TRIANGLE` for `CV_8UC1`. | Row-parallel `CV_32F` fixed thresholds; other modes fall back. |
| `imgproc` | `LUT` | Supported + fast path | `src=CV_8U`, `lut.total()==256`, LUT channels `1` or source channel count. | Row-parallel `CV_8U` table path. |
| `imgproc` | `copyMakeBorder` | Supported + fast path | `CV_8U` / `CV_32F`, `BORDER_CONSTANT`, `REPLICATE`, `REFLECT`, `REFLECT_101`, `WRAP`. | Row-parallel `BORDER_REPLICATE`; other borders fall back. |
| `imgproc` | `filter2D` | Supported + fast path | `CV_8U` / `CV_32F` source, `CV_32FC1` kernel, `ddepth=-1/CV_8U/CV_32F`. | Header row-parallel convolution for the accepted type matrix. |
| `imgproc` | `sepFilter2D` | Supported + fast path | `CV_8U` / `CV_32F` source, `CV_32FC1` vector kernels, `ddepth=-1/CV_8U/CV_32F`. | Header row/column fast path for the accepted type matrix. |
| `imgproc` | `boxFilter`, `blur` | Supported + fast path | `CV_8U` / `CV_32F`, common border modes, `blur` as `boxFilter` semantic wrapper. | Shares a rolling U8 C1 mean with adaptive thresholding on x86. |
| `imgproc` | `GaussianBlur` | Supported + fast path | `CV_8U` / `CV_32F`, odd kernel sizes and sigma-based separable path. | Specialized 3x3 and generic separable header paths. |
| `imgproc` | `Sobel` | Supported + fast path | `CV_8U` / `CV_16S` / `CV_32F` input, `CV_16S` / `CV_32F` output, `ksize=3/5`, first-order derivatives. | `CV_8U`, `ksize=3/5`, first-order header path. |
| `imgproc` | kernel generators, `integral`, `Scharr`, `Laplacian`, `spatialGradient`, `sqrBoxFilter` | Supported | F32/F64 kernel generation, U8 integral sums, derivative extensions, and wide-accumulator square filtering for the documented subset. | Includes specialized Scharr and spatial gradient kernels. |
| `imgproc` | `medianBlur`, `bilateralFilter`, `stackBlur`, `adaptiveThreshold`, `thresholdWithMask`, `equalizeHist`, `applyColorMap` | Supported | U8/F32 nonlinear filters and masked/statistical intensity transforms for the documented type, channel, border, and colormap subsets. | The x86 mean adaptive threshold path shares the optimized box filter. |
| `imgproc` | accumulate family, `blendLinear`, pyramid family, `cvtColorTwoPlane` | Supported | U8/F32 accumulation and blending, fixed-kernel Gaussian pyramids, and separate-plane NV12/NV21 decode. | Includes vectorized U8 C3 blending, accumulation and two-plane YUV420 decoding. |
| `imgproc` | `demosaicing` | WIP | The existing U8 bilinear Bayer implementation remains callable for evaluation, but is excluded from the v0.1 support commitment pending further demand and performance work. | Retain correctness and benchmark evidence; reconsider only in a demand-driven later batch. |
| `imgproc` | affine/perspective matrix generators, rotation matrix, affine inverse | Supported | Point2f/Point2d matrix generation plus F32/F64 2x3 inverse with explicit degenerate-input behavior. | Small fixed-size scalar solve; no fast path is needed. |
| `imgproc` | `remap`, `convertMaps`, `warpAffine`, `warpPerspective`, `getRectSubPix` | Supported | U8/F32 C1/C3/C4 nearest/bilinear geometric sampling, three map layouts, F32/F64 perspective matrices, and sub-pixel patches. | Includes vectorized map conversion, U8 C3 projective sampling and F32 translation scanlines. |
| `imgproc` | `Canny` | Supported + fast path | Image overload for `CV_8UC1`; derivative overload for `CV_16SC1`; `apertureSize=3/5`; L1/L2 gradient. | Fused gradient and non-maximum suppression with hysteresis tracing. |
| `imgproc` | `erode`, `dilate`, `morphologyEx` | Supported + fast path | `CV_8U`; `MORPH_ERODE`, `DILATE`, `OPEN`, `CLOSE`, `GRADIENT`, `TOPHAT`, `BLACKHAT`, `HITMISS`; `HITMISS` limited to `CV_8UC1`. | Shared 3x3 rectangular min/max header path; generic kernels fall back. |
| `pipeline` | `pipe`, `PipelinePlan`, borrowed views, `recipes::modelInput` | Supported + fast path | Ordered packed Gray/BGR/RGB U8/F32 scalar chains, plus the documented packed/NV12/NV21 model-input v1 matrix to continuous batch-1 F32/U8/S8 NCHW/NHWC tensors. | Scalar fallback and direct tensor writes with NEON or AVX2 for eligible [packed F32 pipelines](doc/pipeline-module-design.md). |
| `imgcodecs` | `imread` | Supported | stb-backed `CV_8U` image load with `IMREAD_UNCHANGED`, `IMREAD_GRAYSCALE`, `IMREAD_COLOR`; OpenCV-style BGR/BGRA output for color reads. | Same behavior as baseline. |
| `imgcodecs` | `imwrite` | Supported | `CV_8U` 2D `C1` / `C3` / `C4`; writes `png`, `jpg/jpeg`, `bmp`. | Same behavior as baseline. |
| `highgui` | `namedWindow`, `imshow`, `waitKey`, `destroyWindow`, `destroyAllWindows` | Supported | Optional header-only AppKit/Win32/X11 window and event-loop subset; `imshow` accepts 2D U8 C1/C3/C4. | Uses the separate `cvh::highgui` target. |

## Header-only Contract Tests

The support table above is tied to the header-only test path:

| Contract area | Test / gate |
| --- | --- |
| Public header/module boundary and forbidden source dependencies | `scripts/check_public_headers.sh` |
| Installed public targets and external package consumers | `scripts/check_header_only_contract.sh` |
| `cvh::headers` macro/default behavior | `cvh_header_compile_smoke`, `cvh_include_only_smoke` |
| Imgproc multi-TU ODR | `cvh_imgproc_header_odr_smoke` |
| Core/Imgproc/Imgcodecs per-header compilation | `cvh_*_headers_compile_smoke` |
| Supported Pipeline headers, multi-TU ODR, zero-allocation prepared run, ordered-chain semantics, fusion and Recipe contracts | `cvh_pipeline_*_smoke`, `cvh_test_pipeline` |
| Aggregate and forwarding headers | `cvh_aggregate_headers_compile_smoke` |
| Optional HighGUI header, ODR, lifecycle, and installed consumer | `cvh_highgui_*_smoke`, `cvh_test_highgui` |
| `core` supported baseline | `cvh_test_core` |
| Multi-translation-unit core ODR/link | `cvh_core_header_odr_smoke` |
| `imgproc` supported operators | `cvh_test_imgproc` |
| `imgcodecs` supported read/write subset | `cvh_test_imgcodecs` |

## WIP / Roadmap

[Performance follow-up](doc/p11-release.md#performance-priorities) and
[application integration](doc/p12-adoption.md) are the current priorities.
Benchmark results guide work on end-to-end
preprocessing costs. For implementation details, see the
[tutorials](doc/tutorial/README.md).

## Running the benchmarks

Performance work is benchmark-driven. `cvh::headers` enables all accepted CPU
optimization paths while retaining scalar fallback code. The only public CPU
policy switch is `CVH_ENABLE_OPTIMIZATION`.

To reproduce the [performance table](#performance-vs-opencv), use the
[three-run procedure](benchmark/opencv_compare/README.md#reproduce-a-full-snapshot).
The reports distinguish the algorithm, dispatch path and observed ISA. An
`unknown` ISA means the benchmark could not identify it.

- [Benchmark Framework](benchmark/readme.md) - internal header-only regression and OpenCV upstream compare design
- [OpenCV Compare README](benchmark/opencv_compare/README.md) - product Auto dispatch, optional forced modes and upstream OpenCV
- [OpenCV UI Kernel Migration Checklist](doc/opencv-ui-kernel-migration-checklist.md)

Scripts:

- Runner: `benchmark/opencv_compare/run_compare.sh`
- CI log-only wrapper: `scripts/ci_compare_log_only.sh`

PR admins can toggle compare jobs by comment:

    /cvh-compare on
    /cvh-compare off

`/cvh-compare on` will add the compare label and trigger the dedicated `CI Compare On Demand` workflow immediately.

## Development

Header-only validation:

```bash
./scripts/ci_headers_all.sh
```

The command runs the required UI-enabled header-only gate with
`CVH_ENABLE_OPTIMIZATION=ON`. Core, Imgproc, Pipeline and Imgcodecs are always
header-only. Scalar, Universal Intrinsics and direct ISA paths are inline
header implementations. CI also runs targeted scalar checks against upstream.

Developer tests and benchmarks are disabled in the default product configure.
Enable them explicitly with `CVH_BUILD_TESTS=ON` or
`CVH_BUILD_BENCHMARKS=ON`.

Benchmark targets:

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DCVH_BUILD_BENCHMARKS=ON
cmake --build build-bench --parallel 2 --target \
  cvh_benchmark_core_mat_header \
  cvh_benchmark_imgproc_header \
  cvh_benchmark_pipeline_header \
  cvh_benchmark_cvtcolor_bgr2gray_header \
  cvh_benchmark_resize_bilinear_header
```

Header-only benchmark quick smoke:

```bash
./scripts/ci_benchmark_headers_quick.sh
```

## Repository Layout

- `include/` - public headers and accepted header-only implementation path
- `test/` - correctness and regression tests
- `benchmark/` - performance benchmarks, including `benchmark/opencv_compare/`
- [`doc/`](doc/README.md) - API contracts, guides, benchmarks and validation

## License

This project is licensed under the [Apache License 2.0](LICENSE).
