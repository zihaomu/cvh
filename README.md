# cvh — cv-header-only

**An independent, header-only C++ computer vision library with familiar OpenCV-style APIs.**

`cvh` stands for **cv-header-only**. It provides a focused set of `core`,
`imgproc`, `pipeline`, `imgcodecs`, and optional `highgui` APIs for applications that want familiar
OpenCV-style types and call patterns without linking the OpenCV libraries.
Include the headers directly or link an interface CMake target—there is no
required library build step.

[Documentation](doc/README.md) · [Usage](#usage) · [API coverage](doc/opencv-core-imgproc-api-coverage.md) · [Tutorials](doc/tutorial/README.md)

## Performance vs OpenCV

On a synthetic 1920 × 1080 grayscale image, `Canny` took **6.03 ms** with
cvh and **29.55 ms** with OpenCV on Apple M5. On Intel Xeon the same
case took **4.80 ms** and **39.78 ms**, respectively.

**OpenCV time ÷ cvh time** · Higher favors cvh. At **2×**, cvh takes half the time.

| Selected operation and input | Cases | Apple M5 · macOS | Xeon 8573C · Linux |
| :--- | ---: | ---: | ---: |
| `Canny` · grayscale, 3×3, L1 | 4 | 4.99× | 8.00× |
| `filter2D` · 3×3 cross kernel | 10 | 2.20× | 1.54× |
| `remap` · float and fixed-point maps | 8 | 1.84× | 1.27× |
| `warpPerspective` · bilinear, U8 C3 | 4 | 1.35× | 1.07× |
| `Sobel` · 3×3 horizontal derivative | 6 | 1.28× | 1.56× |
| `transpose` · U8 and F32 | 16 | 1.18× | 1.06× |
| `divide` · U8 and F32 | 16 | 1.06× | 1.00× |
| `resize` · bilinear and nearest | 10 | 0.77× | 0.54× |
| `cvtColor` · packed color and YUV | 17 | 0.75× | 0.37× |
| **All comparable cases** | 369 | **1.001×** | **0.945×** |

cvh was faster in **134 of 369** cases on Apple M5 and **160 of 369** on Linux.
Each operator row includes all comparable variants. The total covers the full
suite, including operations outside this selection.

**2026-12-23** · OpenCV 4.14.0-pre · Release · one thread · cvh Auto dispatch.
Each cell is the geometric mean of per-case median ratios from three runs on
the same host. The Linux measurements used a shared GitHub Actions runner.

**Latest performance report:** [Apple M5](benchmark/opencv_compare/results/2026-12-23-apple-m5-auto-opencv-upstream-performance.en.md) ·
[Linux x86-64](benchmark/opencv_compare/results/2026-12-23-linux-x86-64-auto-opencv-upstream-performance.en.md) ·
[Method, build settings and raw data](benchmark/opencv_compare/results/README.md#current-snapshot)

The [P10 results](doc/p10-performance.md) compare five later optimizations
against earlier cvh builds on Apple M5 and AMD EPYC 9334. The table above
uses the December 23 OpenCV comparison on M5 and Xeon.

## Status

`cvh` is an independent project. OpenCV is the compatibility reference for API
shape, naming and behavior. The OpenCV project has no affiliation with cvh
and does not endorse it.

- **Repository** [github.com/zihaomu/cvh](https://github.com/zihaomu/cvh)
- **Project direction:** pure header-only
- **Brand:** `cvh` (cv-header-only)
- **Default target:** `cvh::headers`
- **Display target:** `cvh::highgui`
- **API scope:** an intentionally aligned subset of OpenCV `core`, `imgproc`,
  and `imgcodecs`, not a drop-in replacement for every OpenCV module
- **Product boundary:** no compiled `.cpp` backend; HighGUI is an explicit
  header-only module with platform GUI link dependencies
- **Default configure:** tests and benchmarks are opt-in, so the default build
  contains only interface targets
- **Performance goal:** benchmark-gated speedups on practical preprocessing/postprocessing hot paths

## Why this project exists

Many real-world deployments need a compact computer vision foundation:

- common image processing operators
- small dependency surface
- simple integration in constrained build environments
- predictable `Mat` memory/layout behavior
- familiar OpenCV-style APIs that reduce migration and learning cost
- fast AI vision preprocessing and postprocessing on selected hot paths

## CMake Targets

The `cvh` CMake package exposes two public header-only targets:

| Target | Role | Behavior |
|---|---|---|
| `cvh::headers` | Compute target | Enables all validated OpenCV Universal Intrinsics and architecture-specific kernels by default, with runtime dispatch and scalar fallback. It has no compiled cvh library. |
| `cvh::highgui` | Optional display target | Inherits `cvh::headers` and provides header-only windows/event handling through AppKit, Win32, or X11. It links the corresponding system GUI libraries but does not build a cvh binary. |

New optimized paths enter `cvh::headers` only after correctness and benchmark acceptance; users do not select individual ISA implementations.

## Usage

The [optional ONNX classifier](doc/p9-model-input.md) reads a photo and
writes model input directly into a CPU tensor allocated by ONNX Runtime.

For CMake users, `cvh::headers` propagates all required include roots. For non-CMake direct include usage, add both `include/` and `include/cvh/3rdparty/opencv_intrin/` to the compiler include path.

```cpp
#include <cvh/cvh.h>
```

CMake integration:

```cmake
find_package(cvh CONFIG REQUIRED)
target_link_libraries(app PRIVATE cvh::headers)
```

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

These are target areas, but they are not yet supported promises in the pure header-only contract:

| Area | Candidate APIs / work | Current intent |
|---|---|---|
| Core SIMD | `add/subtract/multiply/divide/transpose/GEMM` | Extend coverage where the full comparison shows a material gain. |
| SIMD expansion | general `resize`, broader `cvtColor`, YUV fast paths | Use direct OpenCV Universal Intrinsics style first; add platform-specific paths only when benchmark data justifies them. |
| OpenCV compatibility | more flags, depths, borders, and edge cases | Expand only with explicit behavior contracts and regression tests. |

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
