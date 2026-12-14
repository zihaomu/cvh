# cvh P8 forced scalar vs OpenCV on Linux x86-64

[Review and limitations](../README.md) · [Raw CSV](scalar.csv) · [Metadata](scalar.meta.json)

Generated at (UTC): `2026-12-14 08:59:38Z`

## Scope

- `cvh` is a pure header-only library; every CVH row enters through the public `cvh::headers` API.
- The benchmark forces `ScalarOnly`; the CVH implementation label is `cvh_scalar`.
- Direct architecture-specific dispatch is rejected. `CVH algorithm`, `CVH dispatch`, `Observed ISA`, and stage-level `Kernel route` are separate fields; unavailable ISA observation is reported as `unknown` rather than inferred from the host.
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
- CVH implementation: `cvh_scalar`
- Sampling: `warmup=2, iters=10, repeats=5`
- Threads: `1`
- OpenMP: `dynamic=false, proc_bind=close`
- Host: `Linux x86_64`
- CPU: `AMD EPYC 7763 64-Core Processor`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `0216f4aed61afcd2b6c7b47224366728bbe15a59`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `scalar.csv`; metadata: `scalar.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.2119`; median: `0.2532`.
- CVH faster: `52`; OpenCV faster or equal: `317`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.1346 | 0.1711 | 11 | 172 |
| imgproc | 186 | 0.3311 | 0.4554 | 41 | 145 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~6.43x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~2.29x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~3.83x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~5.65x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | OpenCV `~1.51x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~24.04x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.51x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.12x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.47x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | scalar | unknown | 1 | 0.0436 | OpenCV `22.93x` |
| ADD | scalar | scalar | unknown | 16 | 0.0734 | OpenCV `13.63x` |
| BITWISE_AND | phase1_public_header | scalar | unknown | 1 | 0.0385 | OpenCV `25.96x` |
| BITWISE_NOT | phase1_public_header | scalar | unknown | 1 | 0.0275 | OpenCV `36.39x` |
| BITWISE_OR | phase1_public_header | scalar | unknown | 1 | 0.0379 | OpenCV `26.36x` |
| BITWISE_XOR | phase1_public_header | scalar | unknown | 1 | 0.0364 | OpenCV `27.44x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 1.4201 | CVH `1.42x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.8533 | OpenCV `1.17x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2842 | OpenCV `3.52x` |
| CONVERT_FP16 | phase1_public_header | scalar | unknown | 1 | 0.0934 | OpenCV `10.70x` |
| CONVERT_SCALE_ABS | phase1_public_header | scalar | unknown | 1 | 0.1405 | OpenCV `7.12x` |
| COPY_TO | phase1_public_header | scalar | unknown | 1 | 0.6712 | OpenCV `1.49x` |
| COUNT_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 0.0064 | OpenCV `156.62x` |
| DIVIDE | scalar | scalar | unknown | 16 | 0.0699 | OpenCV `14.30x` |
| EXP | phase1_public_header | scalar | unknown | 1 | 0.1794 | OpenCV `5.58x` |
| EXTRACT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0980 | OpenCV `10.21x` |
| FIND_NON_ZERO | phase1_public_header | scalar | unknown | 3 | 0.3376 | OpenCV `2.96x` |
| FLIP | phase1_public_header | scalar | unknown | 1 | 0.5498 | OpenCV `1.82x` |
| FLIP_ND | phase1_public_header | scalar | unknown | 1 | 2.2675 | CVH `2.27x` |
| GEMM | gemm_nn, gemm_nn_packed_b | scalar | unknown | 10 | 0.1555 | OpenCV `6.43x` |
| HAS_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 0.7303 | OpenCV `1.37x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 0.7274 | OpenCV `1.37x` |
| INSERT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0975 | OpenCV `10.26x` |
| IN_RANGE | phase1_public_header | scalar | unknown | 1 | 0.1013 | OpenCV `9.87x` |
| LOG | phase1_public_header | scalar | unknown | 1 | 0.2096 | OpenCV `4.77x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9796 | OpenCV `1.02x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.8552 | OpenCV `1.17x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9554 | OpenCV `1.05x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1495 | OpenCV `6.69x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.3416 | OpenCV `2.93x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.3230 | CVH `1.32x` |
| MAX | phase1_public_header | scalar | unknown | 1 | 0.0362 | OpenCV `27.63x` |
| MEAN | phase1_public_header | scalar | unknown | 1 | 0.0907 | OpenCV `11.03x` |
| MEAN_STD_DEV | phase1_public_header | scalar | unknown | 1 | 0.0283 | OpenCV `35.28x` |
| MIN | phase1_public_header | scalar | unknown | 1 | 0.0312 | OpenCV `32.04x` |
| MIN_MAX_IDX | phase1_public_header | scalar | unknown | 1 | 0.0353 | OpenCV `28.32x` |
| MIN_MAX_LOC | phase1_public_header | scalar | unknown | 1 | 0.0352 | OpenCV `28.38x` |
| MIX_CHANNELS | phase1_public_header | scalar | unknown | 1 | 0.0980 | OpenCV `10.20x` |
| MULTIPLY | scalar | scalar | unknown | 16 | 0.1057 | OpenCV `9.46x` |
| NORM | phase1_public_header | scalar | unknown | 6 | 0.0265 | OpenCV `37.74x` |
| NORMALIZE | phase1_public_header | scalar | unknown | 4 | 0.0296 | OpenCV `33.74x` |
| PATCH_NANS | phase1_public_header | scalar | unknown | 1 | 1.2934 | CVH `1.29x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9192 | OpenCV `1.09x` |
| POW | phase1_public_header | scalar | unknown | 1 | 0.1616 | OpenCV `6.19x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1575 | OpenCV `6.35x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3333 | OpenCV `3.00x` |
| REDUCE | phase1_public_header | scalar | unknown | 10 | 0.0567 | OpenCV `17.65x` |
| REDUCE_ARG_MAX | phase1_public_header | scalar | unknown | 1 | 0.3357 | OpenCV `2.98x` |
| REDUCE_ARG_MIN | phase1_public_header | scalar | unknown | 1 | 0.2916 | OpenCV `3.43x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.8748 | OpenCV `1.14x` |
| ROTATE | phase1_public_header | scalar | unknown | 1 | 0.3101 | OpenCV `3.22x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.5471 | OpenCV `1.83x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.1252 | OpenCV `7.99x` |
| SUBTRACT | scalar | scalar | unknown | 16 | 0.0809 | OpenCV `12.35x` |
| SUM | phase1_public_header | scalar | unknown | 1 | 0.0908 | OpenCV `11.01x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 3.2733 | CVH `3.27x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.8997 | CVH `1.90x` |
| TRANSPOSE | scalar | scalar | unknown | 16 | 0.1271 | OpenCV `7.87x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 0.9990 | OpenCV `1.00x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0467 | OpenCV `21.40x` |
| ACCUMULATE_PRODUCT | phase1_public_header | public_header_baseline | unknown | 1 | 0.0575 | OpenCV `17.40x` |
| ACCUMULATE_SQUARE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0551 | OpenCV `18.14x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | public_header_baseline | unknown | 1 | 0.0840 | OpenCV `11.91x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | scalar | unknown | 1 | 0.2438 | OpenCV `4.10x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0545 | OpenCV `18.35x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.2222 | CVH `1.22x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.5560 | OpenCV `1.80x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.3827 | OpenCV `2.61x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.2566 | OpenCV `3.90x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.6565 | CVH `2.66x` |
| BOX_FILTER | box3x3 | scalar | unknown | 10 | 0.8451 | OpenCV `1.18x` |
| BUILD_PYRAMID | phase1_public_header | scalar | unknown | 1 | 0.1164 | OpenCV `8.59x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.3052 | OpenCV `3.28x` |
| CANNY | canny_ring_nms | scalar | unknown | 4 | 0.5084 | OpenCV `1.97x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.5849 | OpenCV `1.71x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4141 | OpenCV `2.41x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 1.1194 | CVH `1.12x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9951 | OpenCV `1.00x` |
| CONVERT_MAPS | phase1_public_header | public_header_baseline | unknown | 1 | 0.0056 | OpenCV `179.24x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.7184 | OpenCV `1.39x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.7116 | OpenCV `1.41x` |
| CREATE_HANNING_WINDOW | phase1_public_header | scalar | unknown | 1 | 2.9513 | CVH `2.95x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | scalar | unknown | 17 | 0.1942 | OpenCV `5.15x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3824 | OpenCV `2.62x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0679 | OpenCV `14.74x` |
| DILATE | morph_rect3x3 | scalar | unknown | 6 | 0.0190 | OpenCV `52.50x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8841 | OpenCV `1.13x` |
| ERODE | morph_rect3x3 | scalar | unknown | 6 | 0.0194 | OpenCV `51.57x` |
| FILTER2D | cross3_direct | scalar | unknown | 10 | 0.3347 | OpenCV `2.99x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4044 | OpenCV `2.47x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | scalar | unknown | 10 | 1.3395 | CVH `1.34x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.8224 | CVH `1.82x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.9813 | CVH `1.98x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 1.0052 | CVH `1.01x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.2704 | CVH `3.27x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.6845 | CVH `2.68x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.9395 | CVH `11.94x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.7743 | CVH `1.77x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.8799 | CVH `1.88x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7839 | OpenCV `1.28x` |
| INTEGRAL | phase1_public_header | public_header_baseline | unknown | 1 | 0.1470 | OpenCV `6.80x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.3608 | CVH `2.36x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.5611 | CVH `2.56x` |
| LAPLACIAN | derivative3_direct | scalar | unknown | 1 | 0.0159 | OpenCV `62.79x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5403 | OpenCV `1.85x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.1403 | OpenCV `7.13x` |
| MEDIAN_BLUR | median_u8_c1_histogram | scalar | unknown | 1 | 0.0261 | OpenCV `38.36x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 5.2233 | CVH `5.22x` |
| PYR_DOWN | phase1_public_header | scalar | unknown | 1 | 0.2868 | OpenCV `3.49x` |
| PYR_UP | phase1_public_header | scalar | unknown | 1 | 0.1662 | OpenCV `6.02x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.6858 | OpenCV `1.46x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | scalar | unknown | 10 | 0.0934 | OpenCV `10.71x` |
| SCHARR | derivative3_direct | scalar | unknown | 1 | 0.0071 | OpenCV `141.30x` |
| SEP_FILTER2D | binomial3_typed | scalar | unknown | 10 | 0.2627 | OpenCV `3.81x` |
| SOBEL | derivative_convolve | scalar | unknown | 6 | 0.0975 | OpenCV `10.26x` |
| SPATIAL_GRADIENT | spatial_gradient3 | scalar | unknown | 1 | 0.0309 | OpenCV `32.32x` |
| SQR_BOX_FILTER | phase1_public_header | scalar | unknown | 1 | 0.8560 | OpenCV `1.17x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.7847 | CVH `1.78x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.0852 | OpenCV `11.73x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.6636 | OpenCV `1.51x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.6202 | CVH `1.62x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.2749 | OpenCV `3.64x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.178829 | 0.051400 | 0.0436 | phase1_representative_case |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 2.608419 | 0.495381 | 0.1899 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.387915 | 0.070099 | 0.1807 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.387909 | 0.069164 | 0.1783 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 1.160667 | 0.200870 | 0.1731 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.329400 | 2.269362 | 0.5242 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.586354 | 0.186976 | 0.3189 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.587293 | 0.197451 | 0.3362 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.829979 | 0.731840 | 0.3999 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 8.429605 | 0.126604 | 0.0150 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.249716 | 0.017732 | 0.0142 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.248399 | 0.017987 | 0.0144 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.746961 | 0.056705 | 0.0151 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 12.373210 | 0.329072 | 0.0266 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 1.833337 | 0.052542 | 0.0287 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.833976 | 0.051862 | 0.0283 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 5.495920 | 0.161980 | 0.0295 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.635969 | 0.063007 | 0.0385 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.250083 | 0.034354 | 0.0275 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.348140 | 0.051135 | 0.0379 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.442905 | 0.052581 | 0.0364 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.007936 | 0.011271 | 1.4201 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005996 | 0.005117 | 0.8533 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.674092 | 0.191594 | 0.2842 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.388744 | 0.036315 | 0.0934 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.633628 | 0.089051 | 0.1405 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.393226 | 0.263943 | 0.6712 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.672064 | 0.004291 | 0.0064 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 2.614889 | 0.498474 | 0.1906 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.389504 | 0.064861 | 0.1665 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.388814 | 0.068530 | 0.1763 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 1.166723 | 0.199596 | 0.1711 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 6.452963 | 2.168373 | 0.3360 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.926935 | 0.191097 | 0.2062 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.923658 | 0.199735 | 0.2162 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 2.780083 | 0.703980 | 0.2532 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 24.257709 | 0.563511 | 0.0232 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 3.577258 | 0.083355 | 0.0233 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.582452 | 0.083405 | 0.0233 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 10.772797 | 0.248752 | 0.0231 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 71.536766 | 1.697170 | 0.0237 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 10.569004 | 0.248652 | 0.0235 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 10.592240 | 0.248794 | 0.0235 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 31.781037 | 0.752678 | 0.0237 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.057194 | 0.189612 | 0.1794 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.010025 | 0.098960 | 0.0980 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.673864 | 0.194363 | 0.2884 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.264840 | 0.584786 | 0.4623 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.672855 | 0.194127 | 0.2885 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.347711 | 0.191187 | 0.5498 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.349625 | 0.792788 | 2.2675 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 2.580008 | 0.322729 | 0.1251 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 22.465268 | 2.636337 | 0.1174 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 1.092424 | 0.416603 | 0.3814 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.875145 | 0.161567 | 0.1846 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 257.993796 | 21.035969 | 0.0815 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 2.596123 | 0.322988 | 0.1244 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 22.487565 | 2.830763 | 0.1259 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 1.092804 | 0.417231 | 0.3818 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.861640 | 0.161464 | 0.1874 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 258.655258 | 22.612150 | 0.0874 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.000033 | 0.000024 | 0.7303 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.012218 | 0.008888 | 0.7274 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.016756 | 0.099121 | 0.0975 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | scalar | unknown | inrange:bounds=scalar;load=scalar;channel_reduce=scalar | CV_8U | 3 | continuous | 480x640 | 2.989024 | 0.302858 | 0.1013 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.058327 | 0.221876 | 0.2096 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.069676 | 0.069761 | 1.0012 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.010519 | 0.009568 | 0.9096 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.008869 | 0.009098 | 1.0259 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.034472 | 0.033978 | 0.9857 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.207914 | 0.173496 | 0.8345 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.030782 | 0.025602 | 0.8317 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.030586 | 0.028517 | 0.9324 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.091411 | 0.075544 | 0.8264 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.068821 | 0.068193 | 0.9909 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.008725 | 0.007790 | 0.8928 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.008531 | 0.008125 | 0.9524 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.033072 | 0.032706 | 0.9889 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000018 | 0.000003 | 0.1501 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000018 | 0.000003 | 0.1526 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000019 | 0.000003 | 0.1476 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000019 | 0.000003 | 0.1476 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000050 | 0.000017 | 0.3438 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000050 | 0.000017 | 0.3423 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000051 | 0.000017 | 0.3388 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000051 | 0.000017 | 0.3413 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.036480 | 0.043941 | 1.2045 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006057 | 0.008198 | 1.3535 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004920 | 0.007738 | 1.5726 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.016663 | 0.019911 | 1.1949 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.545544 | 0.055943 | 0.0362 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.168548 | 0.287308 | 0.0907 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | scalar | unknown | mean_stddev:load=scalar;accumulate=welford_long_double | CV_32F | 3 | continuous | 480x640 | 7.203403 | 0.204162 | 0.0283 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.639252 | 0.051169 | 0.0312 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.059052 | 0.037391 | 0.0353 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.058180 | 0.037281 | 0.0352 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.047295 | 0.298729 | 0.0980 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 1.970213 | 0.471627 | 0.2394 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.292867 | 0.065710 | 0.2244 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.292648 | 0.070094 | 0.2395 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.873165 | 0.202461 | 0.2319 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 3.592779 | 2.314021 | 0.6441 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.489822 | 0.183102 | 0.3738 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.487571 | 0.195508 | 0.4010 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.527947 | 0.736997 | 0.4823 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 7.781937 | 0.182831 | 0.0235 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.153114 | 0.027110 | 0.0235 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.153541 | 0.027277 | 0.0236 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.457986 | 0.080836 | 0.0234 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 11.242101 | 0.551970 | 0.0491 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 1.662895 | 0.081222 | 0.0488 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.667466 | 0.081982 | 0.0492 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 5.005340 | 0.244536 | 0.0489 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.539354 | 0.058672 | 0.0381 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.057790 | 0.024077 | 0.0228 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.464091 | 0.049665 | 0.0339 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 2.249699 | 0.036405 | 0.0162 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.540819 | 0.055445 | 0.0360 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 2.214155 | 0.044751 | 0.0202 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 2.312063 | 0.074023 | 0.0320 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 3.496423 | 0.084538 | 0.0242 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 3.465083 | 0.093166 | 0.0269 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 2.308688 | 0.085606 | 0.0371 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.027999 | 0.036213 | 1.2934 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.063451 | 0.058326 | 0.9192 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 3.246576 | 0.524492 | 0.1616 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 4.050415 | 0.677026 | 0.1671 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 4.664860 | 0.692190 | 0.1484 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.200681 | 0.045975 | 0.2291 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.543700 | 0.332106 | 0.2151 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.574429 | 0.431567 | 0.7513 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.264573 | 0.029975 | 0.0237 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.453341 | 0.026480 | 0.0182 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.451876 | 0.026766 | 0.0184 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.360023 | 0.026723 | 0.0196 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.262385 | 0.031821 | 0.0252 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.444973 | 0.024712 | 0.0171 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.635329 | 0.937332 | 0.5732 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.541047 | 0.938951 | 0.6093 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.541704 | 1.218139 | 0.7901 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.446184 | 0.026525 | 0.0183 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.083665 | 0.363777 | 0.3357 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.181949 | 0.344694 | 0.2916 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.008169 | 0.007146 | 0.8748 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | scalar | unknown | rotate90_cw:transpose=scalar;flip=scalar;temporary=full | CV_8U | 3 | continuous | 480x640 | 1.201337 | 0.372547 | 0.3101 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.353660 | 0.193501 | 0.5471 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.479198 | 0.059981 | 0.1252 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 1.969982 | 0.494748 | 0.2511 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.292123 | 0.067581 | 0.2313 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.292427 | 0.069246 | 0.2368 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.873201 | 0.201983 | 0.2313 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.428562 | 2.344695 | 0.5294 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.591956 | 0.186478 | 0.3150 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.589998 | 0.199918 | 0.3388 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.882802 | 0.748720 | 0.3977 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 7.786274 | 0.115745 | 0.0149 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.154511 | 0.017419 | 0.0151 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.154141 | 0.018028 | 0.0156 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.458611 | 0.056711 | 0.0164 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 11.847596 | 0.346952 | 0.0293 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 1.758829 | 0.052309 | 0.0297 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.762462 | 0.052977 | 0.0301 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 5.269970 | 0.166222 | 0.0315 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.168299 | 0.287688 | 0.0908 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000003 | 0.000010 | 3.2733 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.059515 | 0.113060 | 1.8997 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 6.784589 | 0.962540 | 0.1419 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.834393 | 0.081768 | 0.0980 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.830316 | 0.118318 | 0.1425 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 2.525243 | 0.390289 | 0.1546 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 9.226258 | 3.378212 | 0.3662 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.860062 | 0.206203 | 0.2398 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.858380 | 0.222937 | 0.2597 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 3.184011 | 0.919749 | 0.2889 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 4.773274 | 0.156482 | 0.0328 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.714213 | 0.027226 | 0.0381 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.710886 | 0.018595 | 0.0262 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 2.126010 | 0.069808 | 0.0328 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 5.835151 | 1.281245 | 0.2196 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.853411 | 0.181080 | 0.2122 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.852954 | 0.181007 | 0.2122 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.595089 | 0.561733 | 0.2165 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.008299 | 0.008291 | 0.9990 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.776662 | 0.036290 | 0.0467 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.781249 | 0.044896 | 0.0575 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.682349 | 0.037621 | 0.0551 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.490969 | 0.041230 | 0.0840 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.823743 | 0.444579 | 0.2438 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 8.521513 | 0.464315 | 0.0545 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.041972 | 2.495773 | 1.2222 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.045864 | 0.025498 | 0.5560 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 6.111068 | 2.338627 | 0.3827 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 3.763469 | 0.965647 | 0.2566 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.003559 | 0.009455 | 2.6565 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.935742 | 0.568769 | 0.6078 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.149932 | 0.091144 | 0.6079 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.148633 | 0.088919 | 0.5982 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.424391 | 0.262421 | 0.6183 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.092862 | 0.176464 | 1.9003 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.259018 | 0.515179 | 1.9890 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.364107 | 0.676354 | 1.8576 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.428755 | 0.253862 | 0.5921 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.475382 | 0.258604 | 0.5440 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.573599 | 0.344620 | 0.6008 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.673957 | 0.078427 | 0.1164 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.087176 | 0.026609 | 0.3052 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 71.757566 | 36.404859 | 0.5073 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 10.612496 | 5.418846 | 0.5106 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 10.634075 | 5.404843 | 0.5083 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 31.842162 | 16.155442 | 0.5074 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000348 | 0.000244 | 0.7012 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000380 | 0.000266 | 0.6999 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000264 | 0.000140 | 0.5307 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000987 | 0.000444 | 0.4494 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.151383 | 0.062686 | 0.4141 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.407704 | 0.456401 | 1.1194 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.018026 | 0.017938 | 0.9951 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 2 | continuous | 480x640 | 34.274594 | 0.191216 | 0.0056 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.298392 | 0.214366 | 0.7184 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.107827 | 0.073654 | 0.6831 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.023471 | 0.010762 | 0.4585 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.024172 | 0.010970 | 0.4538 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.053852 | 0.041570 | 0.7719 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.061792 | 0.049706 | 0.8044 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.155087 | 0.133468 | 0.8606 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.193575 | 0.174050 | 0.8991 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.046635 | 0.038525 | 0.8261 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.060819 | 0.050438 | 0.8293 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.001052 | 0.003105 | 2.9513 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.528479 | 0.041294 | 0.0781 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.215747 | 0.104572 | 0.4847 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.342627 | 0.797877 | 0.5943 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.199653 | 0.124577 | 0.6240 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.200074 | 0.118550 | 0.5925 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.595854 | 0.355094 | 0.5959 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.199663 | 0.124683 | 0.6245 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 1.640316 | 0.179266 | 0.1093 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.159042 | 0.128591 | 0.8085 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.248299 | 0.039151 | 0.1577 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 3.259095 | 0.249221 | 0.0765 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 1.040950 | 0.577566 | 0.5548 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.563182 | 0.121791 | 0.2163 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 5.932436 | 0.167122 | 0.0282 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 3.688062 | 0.166980 | 0.0453 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 7.610848 | 0.218637 | 0.0287 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 3.538862 | 0.194101 | 0.0548 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.435761 | 0.166627 | 0.3824 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 2.175902 | 0.147648 | 0.0679 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 11.450964 | 0.173482 | 0.0152 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.720517 | 0.039114 | 0.0227 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.725553 | 0.035922 | 0.0208 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 5.104271 | 0.086568 | 0.0170 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 4.080737 | 0.079345 | 0.0194 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 5.185676 | 0.104752 | 0.0202 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.240066 | 0.212249 | 0.8841 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 11.236915 | 0.174566 | 0.0155 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.690124 | 0.038739 | 0.0229 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.692635 | 0.035590 | 0.0210 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 5.007895 | 0.086795 | 0.0173 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 4.046266 | 0.081445 | 0.0201 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 5.101776 | 0.103869 | 0.0204 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 3.660909 | 1.148426 | 0.3137 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.556198 | 0.177246 | 0.3187 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.556700 | 0.178894 | 0.3213 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.638423 | 0.515480 | 0.3146 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.273412 | 0.106100 | 0.3881 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.786187 | 0.307450 | 0.3911 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.045827 | 0.395941 | 0.3786 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.639652 | 0.509725 | 0.3109 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 1.635260 | 0.513110 | 0.3138 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.177739 | 0.677553 | 0.3111 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.228539 | 0.092417 | 0.4044 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.619825 | 0.913067 | 1.4731 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.124611 | 0.178318 | 1.4310 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.113782 | 0.168364 | 1.4797 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.296422 | 0.438056 | 1.4778 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.142161 | 0.162536 | 1.1433 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.416440 | 0.478627 | 1.1493 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.529595 | 0.596766 | 1.1268 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.300917 | 0.407868 | 1.3554 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.336666 | 0.516145 | 1.5331 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.402066 | 0.527072 | 1.3109 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000234 | 0.000427 | 1.8224 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000107 | 0.000211 | 1.9813 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.003379 | 0.003397 | 1.0052 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000490 | 0.001602 | 3.2704 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000418 | 0.001123 | 2.6845 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.236940 | 3.291144 | 13.8902 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.038880 | 0.484671 | 12.4658 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.046320 | 0.493190 | 10.6475 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.133098 | 1.467017 | 11.0221 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000073 | 0.000129 | 1.7743 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000010 | 0.000019 | 1.8799 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000170 | 0.000133 | 0.7839 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.688167 | 0.101178 | 0.1470 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000060 | 0.000142 | 2.3608 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000010 | 0.000025 | 2.5611 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 14.895622 | 0.237226 | 0.0159 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 1.396713 | 0.768484 | 0.5502 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.214156 | 0.112990 | 0.5276 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.213964 | 0.112697 | 0.5267 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.630577 | 0.341941 | 0.5423 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.626525 | 0.342187 | 0.5462 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.833510 | 0.457982 | 0.5495 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.536593 | 2.249634 | 0.1360 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.733030 | 2.424052 | 0.1449 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.200930 | 2.039867 | 0.1259 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.559923 | 2.586522 | 0.1562 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median_u8_c1_histogram | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 14.695940 | 0.383122 | 0.0261 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.015264 | 0.079730 | 5.2233 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.441412 | 0.413397 | 0.2868 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.282099 | 0.379313 | 0.1662 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 6.670140 | 7.862328 | 1.1787 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.860278 | 1.201075 | 1.3961 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.331052 | 1.155510 | 0.8681 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 3.220292 | 3.441142 | 1.0686 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 18.972688 | 8.323623 | 0.4387 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 2.712263 | 1.239474 | 0.4570 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.124629 | 1.205500 | 0.3858 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 8.668892 | 3.591408 | 0.4143 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.821496 | 0.161628 | 0.1967 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 1.233282 | 0.471255 | 0.3821 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 1.776180 | 0.324296 | 0.1826 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 1.760334 | 0.322842 | 0.1834 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 22.612226 | 0.313495 | 0.0139 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 3.335380 | 0.054044 | 0.0162 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.343617 | 0.051073 | 0.0153 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 10.011615 | 0.148074 | 0.0148 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.295496 | 0.183636 | 0.6214 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.294390 | 0.186751 | 0.6344 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 12.931873 | 0.091516 | 0.0071 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 5.033674 | 0.795133 | 0.1580 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.764900 | 0.134338 | 0.1756 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.774047 | 0.129507 | 0.1673 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 2.254589 | 0.366875 | 0.1627 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.149092 | 0.109283 | 0.7330 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.388129 | 0.303446 | 0.7818 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.505728 | 0.445024 | 0.8800 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.262135 | 0.358397 | 0.1584 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 2.220279 | 0.368682 | 0.1661 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 3.003550 | 0.468820 | 0.1561 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 7.877817 | 0.586317 | 0.0744 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.180834 | 0.097423 | 0.0825 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.185238 | 0.093205 | 0.0786 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.512165 | 0.271198 | 0.0772 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.956664 | 0.263972 | 0.1349 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.344698 | 0.400020 | 0.1706 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.339079 | 0.103316 | 0.0309 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.413581 | 0.354034 | 0.8560 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.205927 | 0.367509 | 1.7847 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 4.024713 | 0.139083 | 0.0346 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.834635 | 0.091779 | 0.1100 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.123232 | 0.012798 | 0.1039 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.123300 | 0.012728 | 0.1032 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.370615 | 0.040938 | 0.1105 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.880615 | 0.584358 | 0.6636 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.281868 | 5.490910 | 4.2835 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.224214 | 0.845243 | 3.7698 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.224226 | 0.822516 | 3.6682 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.600126 | 2.447683 | 4.0786 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 3.022872 | 1.233037 | 0.4079 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.532325 | 1.617131 | 0.4578 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 3.819996 | 2.252328 | 0.5896 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.576002 | 1.197957 | 2.0798 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.746242 | 1.037542 | 1.3904 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 51.578558 | 14.497889 | 0.2811 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 7.629448 | 2.116853 | 0.2775 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 7.624949 | 2.056177 | 0.2697 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 22.825062 | 6.193754 | 0.2714 | Shared fixed coordinate block and U8 bilinear sampling path |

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
