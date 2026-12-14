# cvh P8 follow-up Auto vs OpenCV on Apple M5

[Review and limitations](2026-12-14-p8-dispatch/README.md) · [Raw CSV](2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.csv) · [Metadata](2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.meta.json)

Generated at (UTC): `2026-12-14 12:57:42Z`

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
- Host: `Darwin arm64`
- CPU: `Apple M5`
- Compiler: `Apple clang version 21.0.0 (clang-2100.0.123.102)`
- Build type: `Release`
- CVH commit: `8bcf50bb11a296d604a317ccee4f282da9aedf37`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.csv`; metadata: `2026-12-14-p8-dispatch-apple-m5-opencv-upstream-performance.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.8541`; median: `0.8076`.
- CVH faster: `113`; OpenCV faster or equal: `256`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.7497 | 0.7700 | 38 | 145 |
| imgproc | 186 | 0.9710 | 0.9336 | 75 | 111 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~4.41x` | OpenCV WITH_LAPACK=ON. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | CVH `~1.25x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.43x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~2.92x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.27x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.04x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~1.41x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | OpenCV `~1.10x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~1.41x` | Template matching uses UI correlation and squared-window integrals; histogram paths use typed scans and method-specialized double reductions | Keep histogram/template numeric and dispatch coverage stable, then continue with random fills |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.8005 | OpenCV `1.25x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.7164 | OpenCV `1.40x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.7080 | OpenCV `1.41x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.4875 | OpenCV `2.05x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.7150 | OpenCV `1.40x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.7096 | OpenCV `1.41x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.8135 | OpenCV `1.23x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7135 | OpenCV `1.40x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.6541 | OpenCV `1.53x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2310 | CVH `1.23x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.5522 | OpenCV `1.81x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 0.9909 | OpenCV `1.01x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0033 | CVH `1.00x` |
| DIVIDE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.7055 | OpenCV `1.42x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.4923 | OpenCV `2.03x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.7524 | CVH `2.75x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 2.6076 | CVH `2.61x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 0.9158 | OpenCV `1.09x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 11.0788 | CVH `11.08x` |
| GEMM | gemm_nn, gemm_nn_packed_b | neon | neon | 10 | 0.2268 | OpenCV `4.41x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.1157 | CVH `1.12x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.0762 | CVH `2.08x` |
| IN_RANGE | phase1_public_header | neon | neon | 1 | 6.9063 | CVH `6.91x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.5465 | OpenCV `1.83x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0046 | CVH `1.00x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0217 | CVH `1.02x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0143 | CVH `1.01x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1380 | OpenCV `7.25x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.4838 | OpenCV `2.07x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9681 | OpenCV `1.03x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.5893 | OpenCV `1.70x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 1.6075 | CVH `1.61x` |
| MEAN_STD_DEV | phase1_public_header | neon | neon | 1 | 0.5922 | OpenCV `1.69x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.6096 | OpenCV `1.64x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.7197 | OpenCV `1.39x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.7020 | OpenCV `1.42x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 3.6168 | CVH `3.62x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.7403 | OpenCV `1.35x` |
| NORM | phase1_public_header | neon | neon | 6 | 0.5167 | OpenCV `1.94x` |
| NORMALIZE | phase1_public_header | neon, opencv_ui | neon, unknown | 4 | 0.6930 | OpenCV `1.44x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 0.8076 | OpenCV `1.24x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.1544 | CVH `1.15x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.9237 | OpenCV `1.08x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.4103 | OpenCV `2.44x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.4778 | OpenCV `2.09x` |
| REDUCE | phase1_public_header | neon, opencv_ui | neon, unknown | 10 | 1.4650 | CVH `1.47x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.9667 | OpenCV `1.03x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.3324 | CVH `1.33x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 1.2668 | CVH `1.27x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.5182 | OpenCV `1.93x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.8256 | OpenCV `1.21x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9705 | OpenCV `1.03x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.7486 | OpenCV `1.34x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 1.3829 | CVH `1.38x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.9313 | OpenCV `1.07x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 4.2048 | CVH `4.20x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.6812 | OpenCV `1.47x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0130 | CVH `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.2445 | OpenCV `4.09x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.2675 | OpenCV `3.74x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.3146 | OpenCV `3.18x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.3480 | OpenCV `2.87x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.6449 | OpenCV `1.55x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.3192 | OpenCV `3.13x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.5407 | OpenCV `1.85x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.9921 | OpenCV `1.01x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.5028 | OpenCV `1.99x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.4101 | OpenCV `2.44x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.3159 | CVH `2.32x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 1.1210 | CVH `1.12x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 0.2910 | OpenCV `3.44x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.5368 | OpenCV `1.86x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 1.0429 | CVH `1.04x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8353 | OpenCV `1.20x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4732 | OpenCV `2.11x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.6382 | OpenCV `1.57x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.0115 | CVH `1.01x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.5889 | OpenCV `1.70x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.5249 | OpenCV `1.90x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9588 | OpenCV `1.04x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 1.8405 | CVH `1.84x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | neon, opencv_ui, scalar | neon, unknown | 17 | 0.7437 | OpenCV `1.34x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2058 | OpenCV `4.86x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0902 | OpenCV `11.09x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6489 | OpenCV `1.54x` |
| EQUALIZE_HIST | phase1_public_header | opencv_ui | unknown | 1 | 1.0575 | CVH `1.06x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6616 | OpenCV `1.51x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 2.2326 | CVH `2.23x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.5119 | OpenCV `1.95x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.6697 | OpenCV `1.49x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.7036 | CVH `1.70x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.8469 | OpenCV `1.18x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.7859 | OpenCV `1.27x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.8652 | CVH `3.87x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.2755 | CVH `2.28x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.2958 | CVH `11.30x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.8940 | OpenCV `1.12x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 0.9336 | OpenCV `1.07x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.8725 | OpenCV `1.15x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.5563 | OpenCV `1.80x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.7383 | CVH `1.74x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 3.6125 | CVH `3.61x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4357 | OpenCV `2.29x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.7943 | OpenCV `1.26x` |
| MATCH_TEMPLATE | opencv_ui | opencv_ui | unknown | 4 | 0.6481 | OpenCV `1.54x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.5918 | OpenCV `1.69x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 1.0489 | CVH `1.05x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.1929 | OpenCV `5.18x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.7164 | OpenCV `1.40x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 1.5285 | CVH `1.53x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | neon, opencv_ui, scalar | neon, unknown | 10 | 0.7919 | OpenCV `1.26x` |
| SCHARR | derivative3_direct | neon | neon | 1 | 1.0816 | CVH `1.08x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 1.7268 | CVH `1.73x` |
| SOBEL | derivative_convolve | neon | neon | 6 | 1.2876 | CVH `1.29x` |
| SPATIAL_GRADIENT | spatial_gradient3 | neon | neon | 1 | 0.7082 | OpenCV `1.41x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.1519 | CVH `1.15x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.1378 | CVH `1.14x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.9282 | OpenCV `1.08x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9589 | OpenCV `1.04x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.8147 | CVH `1.81x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.4681 | OpenCV `2.14x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.041696 | 0.033379 | 0.8005 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.490808 | 0.344921 | 0.7028 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.062000 | 0.045492 | 0.7337 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.051975 | 0.038971 | 0.7498 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.175129 | 0.137462 | 0.7849 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.138663 | 0.920229 | 0.8082 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.195742 | 0.149675 | 0.7647 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.146900 | 0.118108 | 0.8040 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.567738 | 0.461779 | 0.8134 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.105692 | 0.070900 | 0.6708 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.014546 | 0.007237 | 0.4976 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011583 | 0.008537 | 0.7370 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.041504 | 0.031117 | 0.7497 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.328317 | 0.252629 | 0.7695 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.044242 | 0.025575 | 0.5781 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.035683 | 0.028971 | 0.8119 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.132108 | 0.077771 | 0.5887 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.047979 | 0.033971 | 0.7080 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.045950 | 0.022400 | 0.4875 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.047800 | 0.034179 | 0.7150 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.047975 | 0.034042 | 0.7096 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.016551 | 0.013464 | 0.8135 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.012363 | 0.008821 | 0.7135 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.286217 | 0.187221 | 0.6541 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.020650 | 0.025421 | 1.2310 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.153929 | 0.084996 | 0.5522 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.050396 | 0.049938 | 0.9909 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.018821 | 0.018883 | 1.0033 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.435558 | 0.360767 | 0.8283 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.069433 | 0.050963 | 0.7340 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.051950 | 0.038958 | 0.7499 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.198017 | 0.158300 | 0.7994 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.281167 | 1.056504 | 0.8246 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.196571 | 0.154413 | 0.7855 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.157862 | 0.129275 | 0.8189 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.570104 | 0.485388 | 0.8514 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.320825 | 0.781696 | 0.5918 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.168354 | 0.102462 | 0.6086 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.135496 | 0.082225 | 0.6068 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.442508 | 0.328683 | 0.7428 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 3.967062 | 2.651029 | 0.6683 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.510650 | 0.307175 | 0.6015 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.438117 | 0.263054 | 0.6004 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.578804 | 0.922475 | 0.5843 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.370762 | 0.182513 | 0.4923 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034508 | 0.094979 | 2.7524 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.023879 | 0.117608 | 4.9252 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.534771 | 0.456225 | 0.8531 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.027808 | 0.117346 | 4.2198 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.057996 | 0.053112 | 0.9158 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038408 | 0.425517 | 11.0788 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 128x128x128 | 0.056800 | 0.005554 | 0.0978 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 256x256x256 | 0.438354 | 0.035233 | 0.0804 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 256x32x256 | 0.055412 | 0.008804 | 0.1589 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 32x512x64 | 0.033575 | 0.186671 | 5.5598 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 512x512x512 | 3.476084 | 0.272209 | 0.0783 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 128x128x128 | 0.068875 | 0.005788 | 0.0840 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 256x256x256 | 0.428233 | 0.035196 | 0.0822 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 256x32x256 | 0.054250 | 0.008696 | 0.1603 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 32x512x64 | 0.028604 | 0.188400 | 6.5865 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 512x512x512 | 3.436250 | 0.312500 | 0.0909 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000021 | 0.000021 | 1.0000 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.014621 | 0.016313 | 1.1157 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.056892 | 0.118117 | 2.0762 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | neon | neon | inrange:bounds=scalar;type=u8c3;load=neon_deinterleave;compare=inclusive;reduce=channel_and;store=mask;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.024183 | 0.167017 | 6.9063 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.522238 | 0.285400 | 0.5465 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.029508 | 0.029683 | 1.0059 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004346 | 0.004329 | 0.9962 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004363 | 0.004363 | 1.0000 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.012575 | 0.012779 | 1.0162 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.096750 | 0.098929 | 1.0225 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.014508 | 0.016242 | 1.1195 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.014775 | 0.014383 | 0.9735 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.042862 | 0.041921 | 0.9780 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.028837 | 0.029171 | 1.0116 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004112 | 0.004183 | 1.0172 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004121 | 0.004158 | 1.0091 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.012342 | 0.012579 | 1.0192 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000011 | 0.000001 | 0.1315 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000010 | 0.000001 | 0.1427 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000011 | 0.000001 | 0.1314 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000010 | 0.000001 | 0.1469 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000038 | 0.000019 | 0.4847 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000038 | 0.000019 | 0.4868 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000038 | 0.000019 | 0.4843 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000039 | 0.000019 | 0.4796 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.031017 | 0.029788 | 0.9604 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005246 | 0.005242 | 0.9992 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004817 | 0.004875 | 1.0121 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.014712 | 0.013308 | 0.9046 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.052983 | 0.031225 | 0.5893 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.182942 | 0.294075 | 1.6075 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | neon | neon | mean_stddev:pass=two;load=neon_deinterleave;accumulate=f64;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.374704 | 0.221904 | 0.5922 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.053075 | 0.032354 | 0.6096 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.098642 | 0.070996 | 0.7197 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.100092 | 0.070263 | 0.7020 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.080733 | 0.292000 | 3.6168 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.433654 | 0.353117 | 0.8143 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.069825 | 0.050925 | 0.7293 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.052321 | 0.038633 | 0.7384 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.199721 | 0.157775 | 0.7900 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.316354 | 1.066258 | 0.8100 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.196675 | 0.156229 | 0.7944 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.147242 | 0.128683 | 0.8740 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.567725 | 0.475075 | 0.8368 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.105392 | 0.084429 | 0.8011 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.020979 | 0.010738 | 0.5118 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011621 | 0.005887 | 0.5066 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.041642 | 0.031104 | 0.7469 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.330854 | 0.257350 | 0.7778 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.043058 | 0.033892 | 0.7871 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.035683 | 0.028929 | 0.8107 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.133763 | 0.086650 | 0.6478 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059608 | 0.060325 | 1.0120 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.039283 | 0.029421 | 0.7489 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.154938 | 0.060567 | 0.3909 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.148271 | 0.043300 | 0.2920 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.093071 | 0.065917 | 0.7082 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.168287 | 0.052279 | 0.3107 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.099904 | 0.062054 | 0.6211 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.144767 | 0.109346 | 0.7553 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.144617 | 0.119446 | 0.8259 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.204488 | 0.121742 | 0.5954 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.047762 | 0.038575 | 0.8076 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.051654 | 0.059629 | 1.1544 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.670779 | 0.619571 | 0.9237 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.823600 | 0.714942 | 0.3921 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 1.909896 | 0.819992 | 0.4293 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.191088 | 0.044258 | 0.2316 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.556512 | 0.402625 | 0.7235 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.670462 | 0.436508 | 0.6511 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.044271 | 0.045104 | 1.0188 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.080608 | 0.038583 | 0.4787 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.082625 | 0.049825 | 0.6030 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.035425 | 0.038604 | 1.0897 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041638 | 0.044533 | 1.0695 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.044658 | 0.029783 | 0.6669 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.114725 | 0.496113 | 4.3244 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.114654 | 0.838146 | 7.3102 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.050525 | 0.541671 | 10.7208 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041083 | 0.024150 | 0.5878 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.357742 | 0.345838 | 0.9667 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.312754 | 0.416729 | 1.3324 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.011900 | 0.015075 | 1.2668 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.616708 | 0.319563 | 0.5182 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.164867 | 0.136117 | 0.8256 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.052892 | 0.051329 | 0.9705 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.434383 | 0.345458 | 0.7953 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.061721 | 0.042279 | 0.6850 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.051667 | 0.037617 | 0.7281 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.174704 | 0.136008 | 0.7785 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.289650 | 1.051075 | 0.8150 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.195808 | 0.152992 | 0.7813 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.147308 | 0.118771 | 0.8063 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.566987 | 0.460654 | 0.8125 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.110842 | 0.085892 | 0.7749 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.015746 | 0.009371 | 0.5951 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011583 | 0.008642 | 0.7460 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.041617 | 0.031062 | 0.7464 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.320304 | 0.250496 | 0.7821 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.044987 | 0.033888 | 0.7533 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.037517 | 0.028887 | 0.7700 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.125329 | 0.081333 | 0.6490 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.218371 | 0.301979 | 1.3829 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000012 | 0.000011 | 0.9313 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.021583 | 0.090754 | 4.2048 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.940821 | 0.991629 | 1.0540 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.055263 | 0.054392 | 0.9842 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.093383 | 0.091579 | 0.9807 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.497396 | 0.493133 | 0.9914 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 3.240250 | 2.327129 | 0.7182 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.455317 | 0.202813 | 0.4454 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.368117 | 0.213021 | 0.5787 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.576963 | 1.041004 | 0.6601 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.162900 | 0.202663 | 1.2441 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.015800 | 0.014250 | 0.9019 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.008333 | 0.008479 | 1.0175 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.073779 | 0.040383 | 0.5474 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 3.209558 | 1.422500 | 0.4432 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.405925 | 0.126200 | 0.3109 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.288587 | 0.107779 | 0.3735 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.033842 | 0.560146 | 0.5418 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.009300 | 0.009421 | 1.0130 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.144567 | 0.035346 | 0.2445 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.146588 | 0.039217 | 0.2675 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.112187 | 0.035296 | 0.3146 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.113237 | 0.039404 | 0.3480 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.621413 | 0.400737 | 0.6449 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.299804 | 0.414867 | 0.3192 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 3.105397 | 1.678986 | 0.5407 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.019965 | 0.019807 | 0.9921 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.846037 | 1.933621 | 0.5028 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 0.991633 | 0.406637 | 0.4101 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.002947 | 0.006824 | 2.3159 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.393371 | 0.392671 | 0.9982 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.062304 | 0.063400 | 1.0176 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.069046 | 0.071642 | 1.0376 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.154358 | 0.161883 | 1.0488 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.097862 | 0.145492 | 1.4867 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.285733 | 0.414404 | 1.4503 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.340296 | 0.511750 | 1.5038 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.167746 | 0.161071 | 0.9602 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.212958 | 0.196979 | 0.9250 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.237979 | 0.234196 | 0.9841 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.125704 | 0.036575 | 0.2910 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.064000 | 0.034358 | 0.5368 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 37.909350 | 38.401883 | 1.0130 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 5.497196 | 5.765433 | 1.0488 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 5.489800 | 5.747521 | 1.0469 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 16.425142 | 17.467767 | 1.0635 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000318 | 0.000330 | 1.0367 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000341 | 0.000273 | 0.8010 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000188 | 0.000129 | 0.6873 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000309 | 0.000264 | 0.8531 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.105271 | 0.049817 | 0.4732 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.322729 | 0.205971 | 0.6382 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.017872 | 0.018079 | 1.0115 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.192538 | 0.113383 | 0.5889 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.197984 | 0.103930 | 0.5249 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.062796 | 0.061587 | 0.9808 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.010467 | 0.009508 | 0.9084 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.011692 | 0.010696 | 0.9148 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.026467 | 0.025571 | 0.9662 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.039062 | 0.036471 | 0.9337 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.111275 | 0.124204 | 1.1162 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.147154 | 0.139246 | 0.9463 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.026954 | 0.025646 | 0.9515 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.039433 | 0.036554 | 0.9270 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.001646 | 0.003029 | 1.8405 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;alpha=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.037138 | 0.027787 | 0.7482 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.122858 | 0.060204 | 0.4900 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.313383 | 0.312317 | 0.9966 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.052238 | 0.052117 | 0.9977 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.052121 | 0.052163 | 1.0008 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.127854 | 0.128075 | 1.0017 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.052200 | 0.052133 | 0.9987 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.108633 | 0.080733 | 0.7432 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.231500 | 0.087758 | 0.3791 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;shuffle=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.022988 | 0.022800 | 0.9918 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_encode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.181196 | 0.106850 | 0.5897 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.131958 | 0.097888 | 0.7418 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;gray=neon;store=neon;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.057146 | 0.054758 | 0.9582 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.177179 | 0.112808 | 0.6367 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420sp_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.156012 | 0.113363 | 0.7266 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_decode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.166000 | 0.080879 | 0.4872 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.164408 | 0.111171 | 0.6762 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.550904 | 0.113375 | 0.2058 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.833596 | 0.075183 | 0.0902 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.287263 | 0.202863 | 0.7062 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.051213 | 0.029900 | 0.5838 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.049900 | 0.029700 | 0.5952 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.157804 | 0.104950 | 0.6651 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.127550 | 0.084971 | 0.6662 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.164258 | 0.112767 | 0.6865 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.158292 | 0.167387 | 1.0575 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.288092 | 0.202363 | 0.7024 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.051996 | 0.029850 | 0.5741 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.049763 | 0.029775 | 0.5983 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.152792 | 0.104296 | 0.6826 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.126612 | 0.085996 | 0.6792 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.163812 | 0.122800 | 0.7496 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.270604 | 0.788550 | 2.9140 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.047533 | 0.130517 | 2.7458 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.053000 | 0.145313 | 2.7417 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.113658 | 0.347850 | 3.0605 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.082971 | 0.097992 | 1.1810 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.232179 | 0.267200 | 1.1508 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.276171 | 0.336888 | 1.2199 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.115433 | 0.345863 | 2.9962 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.127354 | 0.379367 | 2.9788 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.163554 | 0.506408 | 3.0963 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.210033 | 0.107517 | 0.5119 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.530821 | 0.300671 | 0.5664 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.108617 | 0.043633 | 0.4017 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.118104 | 0.047433 | 0.4016 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.234563 | 0.118717 | 0.5061 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.162712 | 0.157608 | 0.9686 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.432212 | 0.505500 | 1.1696 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.550804 | 0.533362 | 0.9683 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.243421 | 0.124029 | 0.5095 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.333533 | 0.450033 | 1.3493 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.347829 | 0.181046 | 0.5205 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000278 | 0.000474 | 1.7036 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000261 | 0.000221 | 0.8469 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.003290 | 0.002586 | 0.7859 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000587 | 0.002269 | 3.8652 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000535 | 0.001218 | 2.2755 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.135087 | 1.699479 | 12.5806 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.024004 | 0.202771 | 8.4473 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.015408 | 0.202275 | 13.1276 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.056675 | 0.661388 | 11.6698 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000173 | 0.000155 | 0.8940 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000013 | 0.000012 | 0.9336 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000248 | 0.000217 | 0.8725 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.168146 | 0.093546 | 0.5563 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000091 | 0.000158 | 1.7383 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000005 | 0.000020 | 3.6125 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.570312 | 0.248504 | 0.4357 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.341012 | 0.264950 | 0.7770 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.051833 | 0.039287 | 0.7580 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.057546 | 0.044175 | 0.7676 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.139221 | 0.108304 | 0.7779 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.138633 | 0.117696 | 0.8490 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.186346 | 0.156771 | 0.8413 |  |
| MATCH_TEMPLATE | METHOD_0 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 3.833725 | 2.448096 | 0.6386 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 3.440438 | 2.376767 | 0.6908 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 2.903292 | 1.709017 | 0.5886 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 3.389304 | 2.302608 | 0.6794 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.940142 | 0.556342 | 0.5918 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.080967 | 0.084929 | 1.0489 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.593067 | 0.114429 | 0.1929 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.393646 | 0.281996 | 0.7164 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 3.258321 | 7.610513 | 2.3357 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.415600 | 0.978954 | 2.3555 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.629708 | 0.968525 | 1.5381 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.692329 | 3.207267 | 1.8952 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 6.175642 | 7.302563 | 1.1825 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.767129 | 0.992458 | 1.2937 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.979650 | 0.989617 | 1.0102 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.849800 | 3.425808 | 1.2021 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.141942 | 0.122967 | 0.8663 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.401292 | 0.371433 | 0.9256 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | continuous | 480x640 | 0.094404 | 0.085971 | 0.9107 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | roi | 479x641 | 0.105396 | 0.095600 | 0.9071 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.185946 | 0.124392 | 0.6690 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.031800 | 0.020346 | 0.6398 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.031483 | 0.020250 | 0.6432 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.079629 | 0.052933 | 0.6647 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.167679 | 0.131004 | 0.7813 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.166992 | 0.171004 | 1.0240 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | neon | neon | scharr3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.226729 | 0.245221 | 1.0816 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.334792 | 0.901829 | 2.6937 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.060979 | 0.129588 | 2.1251 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.067921 | 0.145213 | 2.1380 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.152467 | 0.344650 | 2.2605 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.113200 | 0.111029 | 0.9808 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.325979 | 0.295067 | 0.9052 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.428971 | 0.376571 | 0.8778 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.154575 | 0.345508 | 2.2352 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.172012 | 0.376492 | 2.1887 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.225958 | 0.505013 | 2.2350 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.764563 | 1.167554 | 1.5271 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 479x641 | 0.130629 | 0.164938 | 1.2626 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.129612 | 0.164721 | 1.2709 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 720x1280 | 0.329379 | 0.435058 | 1.3208 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 3 | continuous | 480x640 | 0.348125 | 0.424004 | 1.2180 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 4 | continuous | 480x640 | 0.480021 | 0.554833 | 1.1559 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | neon | neon | spatial_gradient3_u8c1:border=scalar;interior=neon;store=dx_s16+dy_s16;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.106754 | 0.075600 | 0.7082 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.328342 | 0.378213 | 1.1519 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.204075 | 0.232200 | 1.1378 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.117979 | 0.078204 | 0.6629 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.050792 | 0.050904 | 1.0022 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.008250 | 0.008396 | 1.0177 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.008238 | 0.008329 | 1.0111 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.020467 | 0.020629 | 1.0079 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.326404 | 0.313000 | 0.9589 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.672517 | 3.161008 | 4.7003 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.101258 | 0.422558 | 4.1731 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.100200 | 0.401962 | 4.0116 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.346712 | 1.330158 | 3.8365 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.383450 | 0.699437 | 0.5056 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 1.867675 | 0.937396 | 0.5019 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.992279 | 1.079950 | 0.5421 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.299971 | 1.029092 | 3.4306 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.494500 | 0.740846 | 1.4982 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 21.104183 | 9.645771 | 0.4571 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 3.040737 | 1.350854 | 0.4443 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.043325 | 1.329054 | 0.4367 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 8.990104 | 4.866575 | 0.5413 | Shared fixed coordinate block and U8 bilinear sampling path |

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
