# cvh vs OpenCV Benchmark Report (full)

Generated at (UTC): `2026-12-17 11:01:43Z`

## Scope

- `cvh` is a pure header-only library; every CVH row enters through the public `cvh::headers` API.
- The benchmark uses product `Auto` dispatch; eligible specialized NEON/AVX2 kernels take priority over OpenCV UI and scalar fallbacks.
- Direct architecture-specific dispatch is allowed and recorded. `CVH algorithm`, `CVH dispatch`, `Observed ISA`, and stage-level `Kernel route` remain separate fields; unavailable ISA observation is reported as `unknown` rather than inferred from the host.
- The reference is the upstream OpenCV build recorded in the metadata, running on the same host with matching inputs and parameters.
- The CSV retains a post-timing CVH probe for each supported row. Depending on the operation it is a checksum, scalar result or size. The differential tests check numerical agreement separately.

## Comparison Model

| Layer | Current Implementation | Meaning in This Report |
| --- | --- | --- |
| Public candidate | `cvh::headers` | Runtime mode is recorded by the implementation label (`cvh_auto`, `cvh_ui`, or `cvh_scalar`) |
| Vector dialect | OpenCV Universal Intrinsics | Portable UI kernels selected by the compiler and intrinsics layer |
| Public fallback | Header-only scalar or generic fast path | Algorithm and actual kernel dispatch are recorded separately |
| Reference | Upstream OpenCV `core` / `imgproc` | Same input, dimensions, borders, parameters, and thread setting |

## Run Configuration

- Profile: `full`
- CVH implementation: `cvh_auto`
- Sampling: `warmup=2, iters=10, repeats=5`
- Threads: `1`
- OpenMP: `dynamic=false, proc_bind=close`
- Host: `Linux x86_64`
- CPU: `AMD EPYC 9V45 96-Core Processor`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `6117e2916ea59bb0c3d639b0d9d76be572a752e2`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `auto.csv`; metadata: `auto.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.6655`; median: `0.8319`.
- CVH faster: `120`; OpenCV faster or equal: `249`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.7848 | 0.9847 | 73 | 110 |
| imgproc | 186 | 0.5658 | 0.6685 | 47 | 139 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | CVH `~4.45x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~1.63x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.36x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~1.34x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | OpenCV `~1.04x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.50x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.61x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.39x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~2.97x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 1.0004 | CVH `1.00x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 1.0020 | CVH `1.00x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 1.0033 | CVH `1.00x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9940 | OpenCV `1.01x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 1.0103 | CVH `1.01x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 1.0024 | CVH `1.00x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 1.0876 | CVH `1.09x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 1.1974 | CVH `1.20x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3526 | OpenCV `2.84x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2226 | CVH `1.22x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.5694 | OpenCV `1.76x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 3.6345 | CVH `3.63x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.5925 | OpenCV `1.69x` |
| DIVIDE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.1291 | OpenCV `7.74x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 1.1233 | CVH `1.12x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 4.0946 | CVH `4.09x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 6.3187 | CVH `6.32x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 2.9812 | CVH `2.98x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 7.8867 | CVH `7.89x` |
| GEMM | gemm_nn, gemm_nn_packed_b | avx2 | avx2 | 10 | 4.4504 | CVH `4.45x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.1875 | CVH `1.19x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 0.9761 | OpenCV `1.02x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.4118 | CVH `2.41x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.3300 | OpenCV `3.03x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.8003 | OpenCV `1.25x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9911 | OpenCV `1.01x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0069 | CVH `1.01x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.8872 | OpenCV `1.13x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1225 | OpenCV `8.16x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.6313 | OpenCV `1.58x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.7127 | CVH `1.71x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.9995 | OpenCV `1.00x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.4454 | OpenCV `2.25x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.0530 | OpenCV `18.89x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.0013 | CVH `1.00x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.4807 | OpenCV `2.08x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.5037 | OpenCV `1.99x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 5.7443 | CVH `5.74x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 1.0011 | CVH `1.00x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.4199 | OpenCV `2.38x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.5363 | OpenCV `1.86x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.8872 | CVH `1.89x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.0159 | CVH `1.02x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.7671 | OpenCV `1.30x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1598 | OpenCV `6.26x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.2763 | OpenCV `3.62x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 1.1300 | CVH `1.13x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.6449 | CVH `1.64x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.5621 | CVH `1.56x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9499 | OpenCV `1.05x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.5653 | OpenCV `1.77x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.5381 | OpenCV `1.86x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.1275 | OpenCV `7.84x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 1.0000 | OpenCV `1.00x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.4455 | OpenCV `2.24x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 2.3478 | CVH `2.35x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 2.2455 | CVH `2.25x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.5633 | OpenCV `1.78x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.1925 | CVH `1.19x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4407 | OpenCV `2.27x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.4259 | OpenCV `2.35x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.4069 | OpenCV `2.46x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.4124 | OpenCV `2.42x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.2861 | OpenCV `3.50x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0466 | OpenCV `21.48x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.1758 | CVH `1.18x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.5378 | OpenCV `1.86x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.2542 | OpenCV `3.93x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.3406 | OpenCV `2.94x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 8.3930 | CVH `8.39x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.2513 | OpenCV `3.98x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 1.3160 | CVH `1.32x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4205 | OpenCV `2.38x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 0.7136 | OpenCV `1.40x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.6557 | OpenCV `1.53x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4166 | OpenCV `2.40x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 1.3466 | CVH `1.35x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.0915 | CVH `1.09x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.8025 | OpenCV `1.25x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.6978 | OpenCV `1.43x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.6914 | OpenCV `1.45x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 3.2508 | CVH `3.25x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | opencv_ui, scalar | unknown | 17 | 0.0959 | OpenCV `10.42x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.1648 | OpenCV `6.07x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.1017 | OpenCV `9.83x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.3409 | OpenCV `2.93x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.9108 | OpenCV `1.10x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.3432 | OpenCV `2.91x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.0957 | CVH `1.10x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7721 | OpenCV `1.30x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.9253 | OpenCV `1.08x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.4446 | CVH `1.44x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.3340 | CVH `1.33x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9992 | OpenCV `1.00x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 2.7791 | CVH `2.78x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.8231 | CVH `1.82x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.6632 | CVH `11.66x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.9130 | CVH `1.91x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.5007 | CVH `1.50x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7387 | OpenCV `1.35x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.0623 | OpenCV `16.05x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.4634 | CVH `2.46x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.6786 | CVH `2.68x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.3965 | OpenCV `2.52x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.6448 | OpenCV `1.55x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.1634 | OpenCV `6.12x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.6736 | OpenCV `1.48x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 5.9284 | CVH `5.93x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.7301 | OpenCV `1.37x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.4361 | OpenCV `2.29x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.8246 | OpenCV `1.21x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | opencv_ui, scalar | unknown | 10 | 0.6036 | OpenCV `1.66x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1413 | OpenCV `7.08x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7176 | OpenCV `1.39x` |
| SOBEL | derivative_convolve | opencv_ui, scalar | unknown | 6 | 0.1484 | OpenCV `6.74x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.2931 | OpenCV `3.41x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.5278 | CVH `1.53x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 2.3230 | CVH `2.32x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.2700 | CVH `1.27x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 1.1361 | CVH `1.14x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.9622 | CVH `1.96x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.2715 | OpenCV `3.68x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023460 | 0.023468 | 1.0004 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.236686 | 0.232398 | 0.9819 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.033492 | 0.032947 | 0.9837 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.034548 | 0.034565 | 1.0005 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.083235 | 0.083462 | 1.0027 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.235306 | 1.228673 | 0.9946 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.086544 | 0.081831 | 0.9455 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.088634 | 0.091050 | 1.0273 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.382321 | 0.380201 | 0.9945 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.046828 | 0.053094 | 1.1338 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.006091 | 0.005793 | 0.9510 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.005044 | 0.004971 | 0.9855 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.021358 | 0.024407 | 1.1427 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.155964 | 0.151331 | 0.9703 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.024189 | 0.024368 | 1.0074 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023529 | 0.023749 | 1.0094 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.074660 | 0.069065 | 0.9251 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023354 | 0.023432 | 1.0033 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.014746 | 0.014658 | 0.9940 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023558 | 0.023800 | 1.0103 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023818 | 0.023874 | 1.0024 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.005860 | 0.006374 | 1.0876 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.002999 | 0.003590 | 1.1974 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.326327 | 0.115051 | 0.3526 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.015049 | 0.018399 | 1.2226 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.080177 | 0.045651 | 0.5694 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.041771 | 0.151816 | 3.6345 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003590 | 0.002127 | 0.5925 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.233265 | 0.234063 | 1.0034 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.033198 | 0.032690 | 0.9847 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.034334 | 0.034529 | 1.0057 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.084919 | 0.084767 | 0.9982 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.266073 | 1.263425 | 0.9979 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.083346 | 0.080834 | 0.9699 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.087977 | 0.089385 | 1.0160 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.400726 | 0.403515 | 1.0070 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 17.187666 | 0.283606 | 0.0165 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 2.370133 | 0.040734 | 0.0172 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 2.420241 | 0.040608 | 0.0168 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 7.831369 | 0.129379 | 0.0165 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 51.390643 | 0.850250 | 0.0165 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 7.333938 | 0.120084 | 0.0164 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 7.577678 | 0.129967 | 0.0172 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 22.988079 | 0.382868 | 0.0167 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.100300 | 0.112662 | 1.1233 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.012813 | 0.052466 | 4.0946 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.005388 | 0.076545 | 14.2060 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.251832 | 0.314174 | 1.2476 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.005403 | 0.076912 | 14.2348 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033343 | 0.099404 | 2.9812 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033240 | 0.262157 | 7.8867 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.030090 | 0.178452 | 5.9307 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.239225 | 1.194909 | 4.9949 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.029978 | 0.092252 | 3.0773 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.015693 | 0.107437 | 6.8463 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.041623 | 9.535623 | 4.6706 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.030664 | 0.125316 | 4.0867 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.244331 | 1.115064 | 4.5637 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.029928 | 0.092114 | 3.0778 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.015848 | 0.070088 | 4.4225 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.156648 | 8.881315 | 4.1181 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000016 | 0.000019 | 1.1875 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004241 | 0.004140 | 0.9761 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.021910 | 0.052843 | 2.4118 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.428437 | 0.141372 | 0.3300 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.141639 | 0.113349 | 0.8003 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.036807 | 0.033448 | 0.9087 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003129 | 0.003034 | 0.9696 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003136 | 0.003474 | 1.1079 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.015198 | 0.015020 | 0.9883 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.085247 | 0.082607 | 0.9690 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.011905 | 0.012156 | 1.0211 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.011799 | 0.012657 | 1.0727 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.042106 | 0.040774 | 0.9684 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.036928 | 0.036679 | 0.9933 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.002396 | 0.002293 | 0.9574 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003741 | 0.002448 | 0.6544 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.014722 | 0.014657 | 0.9956 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000010 | 0.000001 | 0.1224 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000010 | 0.000001 | 0.1195 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000011 | 0.000001 | 0.1228 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000010 | 0.000001 | 0.1255 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000027 | 0.000017 | 0.6332 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000027 | 0.000017 | 0.6297 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000028 | 0.000018 | 0.6314 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000027 | 0.000017 | 0.6311 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.017260 | 0.020443 | 1.1844 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.002341 | 0.004555 | 1.9453 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.002046 | 0.004334 | 2.1184 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.005613 | 0.009895 | 1.7627 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023876 | 0.023864 | 0.9995 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.412864 | 0.183899 | 0.4454 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 1.054785 | 0.055852 | 0.0530 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023819 | 0.023850 | 1.0013 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.026403 | 0.012692 | 0.4807 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.026258 | 0.013226 | 0.5037 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.026464 | 0.152018 | 5.7443 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.229510 | 0.247713 | 1.0793 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.033106 | 0.032516 | 0.9822 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.034479 | 0.034421 | 0.9983 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.085363 | 0.085578 | 1.0025 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.338538 | 1.232036 | 0.9204 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.082061 | 0.081422 | 0.9922 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.087570 | 0.087011 | 0.9936 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.401000 | 0.384683 | 0.9593 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.066533 | 0.066841 | 1.0046 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009043 | 0.009341 | 1.0330 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009030 | 0.009271 | 1.0267 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.029402 | 0.029784 | 1.0130 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.208260 | 0.199918 | 0.9599 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.028942 | 0.029107 | 1.0057 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.028136 | 0.028608 | 1.0168 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.090048 | 0.093611 | 1.0396 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057538 | 0.023105 | 0.4016 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.018358 | 0.010600 | 0.5774 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.054989 | 0.021405 | 0.3893 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.030000 | 0.013598 | 0.4533 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.046471 | 0.021452 | 0.4616 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.037094 | 0.010760 | 0.2901 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.053125 | 0.032070 | 0.6037 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.064650 | 0.034739 | 0.5373 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.071195 | 0.032021 | 0.4498 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.061349 | 0.034792 | 0.5671 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.009719 | 0.018341 | 1.8872 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.037936 | 0.038541 | 1.0159 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.361336 | 0.277165 | 0.7671 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 2.472011 | 0.427496 | 0.1729 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 2.846436 | 0.420074 | 0.1476 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.115872 | 0.028933 | 0.2497 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.013294 | 0.234106 | 0.2310 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.699692 | 0.255777 | 0.3656 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.053285 | 0.010394 | 0.1951 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.027671 | 0.012988 | 0.4694 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.026981 | 0.013195 | 0.4891 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042636 | 0.012794 | 0.3001 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.044128 | 0.010313 | 0.2337 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.030909 | 0.009152 | 0.2961 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.030726 | 0.717183 | 23.3409 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.031587 | 0.753457 | 23.8536 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041314 | 0.891558 | 21.5798 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.029578 | 0.008991 | 0.3040 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.152989 | 0.251656 | 1.6449 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.153767 | 0.240200 | 1.5621 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003880 | 0.003686 | 0.9499 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.349890 | 0.197798 | 0.5653 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.155999 | 0.083949 | 0.5381 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.323104 | 0.041199 | 0.1275 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.230982 | 0.234653 | 1.0159 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.033495 | 0.032911 | 0.9826 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.034516 | 0.034658 | 1.0041 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.086855 | 0.086774 | 0.9991 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.235219 | 1.312125 | 1.0623 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.085005 | 0.081731 | 0.9615 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.087769 | 0.090358 | 1.0295 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.387268 | 0.380524 | 0.9826 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.053218 | 0.053168 | 0.9991 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.005116 | 0.004938 | 0.9653 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.005027 | 0.004943 | 0.9834 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.024594 | 0.024526 | 0.9972 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.157690 | 0.154596 | 0.9804 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.024246 | 0.024352 | 1.0044 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023701 | 0.023759 | 1.0025 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.068001 | 0.070396 | 1.0352 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.415425 | 0.185061 | 0.4455 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000002 | 0.000005 | 2.3478 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.027090 | 0.060831 | 2.2455 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.495268 | 0.434446 | 0.8772 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.030039 | 0.028682 | 0.9548 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.072789 | 0.069853 | 0.9597 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.221009 | 0.220325 | 0.9969 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 6.170139 | 2.845432 | 0.4612 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.351385 | 0.112373 | 0.3198 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.359787 | 0.119032 | 0.3308 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.616069 | 0.573692 | 0.3550 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.083474 | 0.082569 | 0.9892 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010865 | 0.010444 | 0.9612 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011634 | 0.011240 | 0.9662 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.043124 | 0.042014 | 0.9743 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.305814 | 0.648413 | 0.2812 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.297991 | 0.090633 | 0.3041 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.322103 | 0.099006 | 0.3074 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.899094 | 0.282593 | 0.3143 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.002492 | 0.002971 | 1.1925 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.035370 | 0.015589 | 0.4407 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046019 | 0.019602 | 0.4259 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.035874 | 0.014598 | 0.4069 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.039157 | 0.016147 | 0.4124 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.731312 | 0.209202 | 0.2861 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 6.367606 | 0.296474 | 0.0466 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.360397 | 1.599618 | 1.1758 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.032273 | 0.017355 | 0.5378 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.475069 | 0.883285 | 0.2542 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 1.815447 | 0.618422 | 0.3406 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001441 | 0.012093 | 8.3930 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.921739 | 0.143623 | 0.1558 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.138209 | 0.025322 | 0.1832 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.141410 | 0.024835 | 0.1756 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.415511 | 0.063101 | 0.1519 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.069913 | 0.058810 | 0.8412 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.375904 | 0.202442 | 0.5385 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.291741 | 0.297404 | 1.0194 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.415223 | 0.059590 | 0.1435 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.437922 | 0.062119 | 0.1418 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.580043 | 0.081267 | 0.1401 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.037921 | 0.049903 | 1.3160 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.036760 | 0.015456 | 0.4205 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 36.367808 | 26.261067 | 0.7221 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 5.430186 | 3.824237 | 0.7043 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 5.477003 | 3.919384 | 0.7156 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 15.875405 | 11.310961 | 0.7125 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000219 | 0.000194 | 0.8874 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000243 | 0.000185 | 0.7606 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000155 | 0.000103 | 0.6646 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000717 | 0.000295 | 0.4121 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.075759 | 0.031559 | 0.4166 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.235869 | 0.317630 | 1.3466 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.012263 | 0.013386 | 1.0915 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.162691 | 0.130558 | 0.8025 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.180201 | 0.125741 | 0.6978 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.049978 | 0.035019 | 0.7007 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.012445 | 0.004744 | 0.3812 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.011839 | 0.004492 | 0.3794 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.025294 | 0.015775 | 0.6237 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.030355 | 0.021123 | 0.6959 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.070789 | 0.147755 | 2.0873 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.095214 | 0.081545 | 0.8564 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.024303 | 0.016108 | 0.6628 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.031962 | 0.022156 | 0.6932 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000683 | 0.002220 | 3.2508 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.302239 | 0.018205 | 0.0602 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.127605 | 0.046522 | 0.3646 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.938979 | 0.213068 | 0.2269 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.140356 | 0.034817 | 0.2481 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.142290 | 0.032397 | 0.2277 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.419133 | 0.095124 | 0.2270 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.137785 | 0.034275 | 0.2488 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.605747 | 0.040876 | 0.0675 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.093848 | 0.070114 | 0.7471 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.131577 | 0.015677 | 0.1191 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 2.011543 | 0.069118 | 0.0344 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.617969 | 0.421231 | 0.6816 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.314144 | 0.033082 | 0.1053 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 4.859886 | 0.039173 | 0.0081 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 2.886814 | 0.038547 | 0.0134 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 5.298008 | 0.063903 | 0.0121 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 2.871205 | 0.046424 | 0.0162 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.228125 | 0.037586 | 0.1648 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.936525 | 0.095272 | 0.1017 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.277246 | 0.096714 | 0.3488 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.058653 | 0.020186 | 0.3442 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.056796 | 0.019213 | 0.3383 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.136471 | 0.047081 | 0.3450 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.133150 | 0.045096 | 0.3387 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.168935 | 0.055921 | 0.3310 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.134456 | 0.122467 | 0.9108 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.264414 | 0.096594 | 0.3653 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.057636 | 0.020314 | 0.3524 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.055548 | 0.018932 | 0.3408 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.136754 | 0.047802 | 0.3496 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.135346 | 0.044049 | 0.3255 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.168575 | 0.055162 | 0.3272 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.287103 | 0.430080 | 1.4980 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.054540 | 0.067179 | 1.2317 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.055169 | 0.066274 | 1.2013 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.132541 | 0.191013 | 1.4412 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.062034 | 0.053034 | 0.8549 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.482294 | 0.164116 | 0.3403 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.230147 | 0.210276 | 0.9137 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.131323 | 0.188142 | 1.4327 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.138985 | 0.195745 | 1.4084 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.174988 | 0.254649 | 1.4552 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.066771 | 0.051555 | 0.7721 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.507344 | 0.460247 | 0.9072 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.083982 | 0.087186 | 1.0381 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.082664 | 0.089644 | 1.0844 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.234215 | 0.236483 | 1.0097 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.116518 | 0.095924 | 0.8233 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.347345 | 0.289366 | 0.8331 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.871699 | 0.791560 | 0.9081 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.232040 | 0.208480 | 0.8985 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.250070 | 0.234077 | 0.9360 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.309603 | 0.263623 | 0.8515 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000154 | 0.000223 | 1.4446 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000099 | 0.000132 | 1.3340 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.002236 | 0.002234 | 0.9992 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000458 | 0.001273 | 2.7791 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000319 | 0.000582 | 1.8231 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.102304 | 1.226344 | 11.9872 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.015822 | 0.181405 | 11.4655 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.015009 | 0.181579 | 12.0983 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.048337 | 0.537922 | 11.1286 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000041 | 0.000079 | 1.9130 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000008 | 0.000011 | 1.5007 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000172 | 0.000127 | 0.7387 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.366310 | 0.022817 | 0.0623 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000037 | 0.000091 | 2.4634 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000005 | 0.000013 | 2.6786 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.321054 | 0.127297 | 0.3965 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.731578 | 0.480999 | 0.6575 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.112806 | 0.071425 | 0.6332 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.113745 | 0.072027 | 0.6332 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.333661 | 0.215041 | 0.6445 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.331766 | 0.213405 | 0.6432 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.429109 | 0.282259 | 0.6578 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 9.251954 | 1.509327 | 0.1631 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 9.315814 | 1.598722 | 0.1716 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 9.091573 | 1.315884 | 0.1447 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 9.389158 | 1.653703 | 0.1761 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.296915 | 0.200014 | 0.6736 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.009540 | 0.056554 | 5.9284 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.279808 | 0.204277 | 0.7301 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.500169 | 0.218120 | 0.4361 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 3.123181 | 4.360047 | 1.3960 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.383187 | 0.667393 | 1.7417 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.676285 | 0.653898 | 0.9669 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.495019 | 1.864220 | 1.2470 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 8.318836 | 4.689463 | 0.5637 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 1.166587 | 0.664163 | 0.5693 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.455990 | 0.669908 | 0.4601 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 3.848898 | 1.901189 | 0.4940 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.164795 | 0.110934 | 0.6732 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.504305 | 0.295072 | 0.5851 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.598974 | 0.194237 | 0.3243 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.884047 | 0.192332 | 0.2176 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.309380 | 0.246714 | 0.7974 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.047168 | 0.038599 | 0.8183 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046253 | 0.036767 | 0.7949 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.138899 | 0.115555 | 0.8319 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.154166 | 0.103655 | 0.6724 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.154362 | 0.122963 | 0.7966 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.380098 | 0.053691 | 0.1413 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.442516 | 0.363000 | 0.8203 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.079077 | 0.061557 | 0.7784 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.080696 | 0.060654 | 0.7516 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.207901 | 0.167120 | 0.8038 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.106953 | 0.058398 | 0.5460 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.331130 | 0.190078 | 0.5740 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.391870 | 0.250180 | 0.6384 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.206354 | 0.157360 | 0.7626 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.214432 | 0.170163 | 0.7936 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.281172 | 0.217874 | 0.7749 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 2.413890 | 0.361535 | 0.1498 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.372471 | 0.054738 | 0.1470 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.376626 | 0.053186 | 0.1412 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 1.105973 | 0.157793 | 0.1427 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.083474 | 0.161193 | 0.1488 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.356097 | 0.219180 | 0.1616 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.183864 | 0.053889 | 0.2931 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.109531 | 0.167340 | 1.5278 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.099011 | 0.230003 | 2.3230 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.070679 | 0.063681 | 0.9010 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.037437 | 0.037904 | 1.0125 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.002822 | 0.005040 | 1.7857 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.002923 | 0.005353 | 1.8311 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.015172 | 0.016804 | 1.1076 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.385344 | 0.437770 | 1.1361 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.525505 | 3.224168 | 6.1354 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.100367 | 0.497294 | 4.9548 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.099794 | 0.479531 | 4.8052 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.254491 | 1.399281 | 5.4983 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.809775 | 0.738099 | 0.4078 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 2.152890 | 0.848865 | 0.3943 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 2.307778 | 1.507927 | 0.6534 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.251711 | 0.689107 | 2.7377 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.326490 | 0.609349 | 1.8664 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 30.147039 | 7.973106 | 0.2645 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 4.492533 | 1.248673 | 0.2779 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 4.481406 | 1.205931 | 0.2691 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 13.057865 | 3.587692 | 0.2748 | Shared fixed coordinate block and U8 bilinear sampling path |

## Unsupported Cases

| Suite | Op | Variant | Shape | Status | Note |
| --- | --- | --- | --- | --- | --- |
| imgproc | CVTCOLOR | BGR2NV12_u8 | 480x640 | UNSUPPORTED | upstream OpenCV has NV12 decode but no single-call BGR-to-NV12 encoder |

## Notes

- Ratios use `OpenCV time / CVH time`: values above `1` mean CVH is faster, and values below `1` mean OpenCV is faster.
- Table timings use the minimum per-iteration time across repeats to reduce system-noise effects; this report is not a cross-machine ranking.
- Mat cases compare matching allocation/reuse semantics; imgproc cases align input dimensions, types, kernels, borders, and primary parameters.
- Historical CSV files without `algorithm_path`, `isa_observed`, or `kernel_route` remain renderable: their old dispatch label is used as the algorithm and stage-route fallback, and ISA is shown as `unknown`.
- `headers_baseline` describes a public header fallback for an operator without a UI kernel; it is not a separate target or implementation profile.
- Raw CSV and metadata files are reproducible run artifacts; date-named Markdown files are milestone snapshots.
