# cvh P8 follow-up Auto vs OpenCV on Apple M5

[Review and limitations](2026-12-15-p8-rows/README.md) · [Raw CSV](2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.csv) · [Metadata](2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.meta.json)

Generated at (UTC): `2026-12-15 08:15:00Z`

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
- CVH commit: `57a4df82078923d44a6730ca8872ab93eaf634d1`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.csv`; metadata: `2026-12-15-p8-rows-apple-m5-opencv-upstream-performance.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.8705`; median: `0.8135`.
- CVH faster: `102`; OpenCV faster or equal: `267`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.7653 | 0.7793 | 31 | 152 |
| imgproc | 186 | 0.9881 | 0.9229 | 71 | 115 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~4.41x` | OpenCV WITH_LAPACK=ON. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | CVH `~1.24x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.34x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~2.93x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.29x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.04x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~1.50x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | OpenCV `~1.03x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~1.37x` | Template matching uses UI correlation and squared-window integrals; histogram paths use typed scans and method-specialized double reductions | Keep histogram/template numeric and dispatch coverage stable, then continue with random fills |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.8176 | OpenCV `1.22x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.7809 | OpenCV `1.28x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.7080 | OpenCV `1.41x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.4613 | OpenCV `2.17x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.7188 | OpenCV `1.39x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.7110 | OpenCV `1.41x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.9722 | OpenCV `1.03x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7302 | OpenCV `1.37x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.6534 | OpenCV `1.53x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2168 | CVH `1.22x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.6010 | OpenCV `1.66x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 0.9921 | OpenCV `1.01x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.9974 | OpenCV `1.00x` |
| DIVIDE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.6940 | OpenCV `1.44x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.4758 | OpenCV `2.10x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.7977 | CVH `2.80x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 2.9429 | CVH `2.94x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 0.9986 | OpenCV `1.00x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 7.8056 | CVH `7.81x` |
| GEMM | gemm_nn, gemm_nn_packed_b | neon | neon | 10 | 0.2269 | OpenCV `4.41x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.6640 | OpenCV `1.51x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.8466 | CVH `1.85x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 3.0284 | CVH `3.03x` |
| IN_RANGE | phase1_public_header | neon | neon | 1 | 6.8480 | CVH `6.85x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.5627 | OpenCV `1.78x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0042 | CVH `1.00x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0969 | CVH `1.10x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0025 | CVH `1.00x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1407 | OpenCV `7.11x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.4810 | OpenCV `2.08x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9491 | OpenCV `1.05x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.6439 | OpenCV `1.55x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 1.9990 | CVH `2.00x` |
| MEAN_STD_DEV | phase1_public_header | neon | neon | 1 | 0.7967 | OpenCV `1.26x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.5328 | OpenCV `1.88x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.7014 | OpenCV `1.43x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.7116 | OpenCV `1.41x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 3.6593 | CVH `3.66x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.7898 | OpenCV `1.27x` |
| NORM | phase1_public_header | neon | neon | 6 | 0.6589 | OpenCV `1.52x` |
| NORMALIZE | phase1_public_header | neon, opencv_ui | neon, unknown | 4 | 0.7013 | OpenCV `1.43x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.3761 | CVH `1.38x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9984 | OpenCV `1.00x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.6216 | OpenCV `1.61x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.3892 | OpenCV `2.57x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.5024 | OpenCV `1.99x` |
| REDUCE | phase1_public_header | neon, opencv_ui | neon, unknown | 10 | 1.2344 | CVH `1.23x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.0380 | CVH `1.04x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9390 | OpenCV `1.06x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9559 | OpenCV `1.05x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4170 | OpenCV `2.40x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.8249 | OpenCV `1.21x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9650 | OpenCV `1.04x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.7854 | OpenCV `1.27x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 1.9963 | CVH `2.00x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 3.0369 | CVH `3.04x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.6877 | OpenCV `1.45x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0502 | CVH `1.05x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4186 | OpenCV `2.39x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.2682 | OpenCV `3.73x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.3123 | OpenCV `3.20x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.3465 | OpenCV `2.89x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.6477 | OpenCV `1.54x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.3279 | OpenCV `3.05x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.5677 | OpenCV `1.76x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8919 | OpenCV `1.12x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.4940 | OpenCV `2.02x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.4077 | OpenCV `2.45x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.5322 | CVH `2.53x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 1.0928 | CVH `1.09x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 0.2877 | OpenCV `3.48x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.6451 | OpenCV `1.55x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 1.0799 | CVH `1.08x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8466 | OpenCV `1.18x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4988 | OpenCV `2.00x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7746 | OpenCV `1.29x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9744 | OpenCV `1.03x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.5882 | OpenCV `1.70x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.5244 | OpenCV `1.91x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9617 | OpenCV `1.04x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 1.8396 | CVH `1.84x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | neon, opencv_ui, scalar | neon, unknown | 17 | 0.7463 | OpenCV `1.34x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2130 | OpenCV `4.69x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0912 | OpenCV `10.97x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6566 | OpenCV `1.52x` |
| EQUALIZE_HIST | phase1_public_header | opencv_ui | unknown | 1 | 1.0546 | CVH `1.05x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.7086 | OpenCV `1.41x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 2.1544 | CVH `2.15x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.8260 | OpenCV `1.21x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.6822 | OpenCV `1.47x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0825 | CVH `2.08x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.8071 | OpenCV `1.24x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9682 | OpenCV `1.03x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 4.1587 | CVH `4.16x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.5498 | CVH `2.55x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.2986 | CVH `11.30x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.9022 | OpenCV `1.11x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7016 | OpenCV `1.43x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.5607 | OpenCV `1.78x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0680 | CVH `2.07x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 3.5000 | CVH `3.50x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4693 | OpenCV `2.13x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.7771 | OpenCV `1.29x` |
| MATCH_TEMPLATE | opencv_ui | opencv_ui | unknown | 4 | 0.6528 | OpenCV `1.53x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.6368 | OpenCV `1.57x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 1.0038 | CVH `1.00x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.1924 | OpenCV `5.20x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.7157 | OpenCV `1.40x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 1.6443 | CVH `1.64x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | neon, opencv_ui, scalar | neon, unknown | 10 | 0.7772 | OpenCV `1.29x` |
| SCHARR | derivative3_direct | neon | neon | 1 | 1.2195 | CVH `1.22x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 1.7017 | CVH `1.70x` |
| SOBEL | derivative_convolve | neon | neon | 6 | 1.2883 | CVH `1.29x` |
| SPATIAL_GRADIENT | spatial_gradient3 | neon | neon | 1 | 0.7017 | OpenCV `1.43x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.5210 | CVH `1.52x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.3180 | CVH `1.32x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.9881 | OpenCV `1.01x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9193 | OpenCV `1.09x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.8247 | CVH `1.82x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.4425 | OpenCV `2.26x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.029175 | 0.023854 | 0.8176 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.280767 | 0.224329 | 0.7990 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044554 | 0.033187 | 0.7449 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.041554 | 0.030158 | 0.7258 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.114971 | 0.091383 | 0.7948 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.753038 | 0.613012 | 0.8141 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.122433 | 0.095971 | 0.7839 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.111221 | 0.090804 | 0.8164 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.333217 | 0.269000 | 0.8073 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.068046 | 0.055575 | 0.8167 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010771 | 0.008058 | 0.7482 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009325 | 0.007112 | 0.7627 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.032796 | 0.024742 | 0.7544 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.203262 | 0.160175 | 0.7880 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.032063 | 0.024646 | 0.7687 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.027075 | 0.022067 | 0.8150 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.093238 | 0.071079 | 0.7623 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033792 | 0.023925 | 0.7080 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033096 | 0.015267 | 0.4613 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033558 | 0.024121 | 0.7188 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033537 | 0.023846 | 0.7110 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.005810 | 0.005649 | 0.9722 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004679 | 0.003417 | 0.7302 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.159083 | 0.103950 | 0.6534 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.015779 | 0.019200 | 1.2168 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.107875 | 0.064829 | 0.6010 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.024146 | 0.023954 | 0.9921 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009562 | 0.009538 | 0.9974 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.270913 | 0.223225 | 0.8240 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044688 | 0.031708 | 0.7096 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.040096 | 0.029663 | 0.7398 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.115392 | 0.093025 | 0.8062 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.793392 | 0.753642 | 0.9499 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.122396 | 0.096167 | 0.7857 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.111579 | 0.091417 | 0.8193 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.367138 | 0.318775 | 0.8683 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.814971 | 0.484983 | 0.5951 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.122833 | 0.074521 | 0.6067 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.109950 | 0.066725 | 0.6069 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.370746 | 0.215575 | 0.5815 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.446600 | 1.457087 | 0.5956 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.371462 | 0.223475 | 0.6016 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.335804 | 0.200429 | 0.5969 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.086733 | 0.623542 | 0.5738 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.164488 | 0.078271 | 0.4758 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.016313 | 0.045637 | 2.7977 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011900 | 0.081679 | 6.8638 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.391667 | 0.211954 | 0.5412 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011912 | 0.081737 | 6.8615 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017646 | 0.017621 | 0.9986 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017646 | 0.137738 | 7.8056 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 128x128x128 | 0.035304 | 0.003458 | 0.0980 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 256x256x256 | 0.272092 | 0.021958 | 0.0807 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 256x32x256 | 0.034588 | 0.005229 | 0.1512 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 32x512x64 | 0.020742 | 0.116475 | 5.6155 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 512x512x512 | 2.164500 | 0.169375 | 0.0783 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 128x128x128 | 0.033971 | 0.003421 | 0.1007 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 256x256x256 | 0.267125 | 0.021571 | 0.0808 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 256x32x256 | 0.033871 | 0.005554 | 0.1640 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 32x512x64 | 0.017850 | 0.116325 | 6.5168 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 512x512x512 | 2.062125 | 0.163084 | 0.0791 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000013 | 0.000008 | 0.6640 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003667 | 0.006771 | 1.8466 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.015283 | 0.046283 | 3.0284 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | neon | neon | inrange:bounds=scalar;type=u8c3;load=neon_deinterleave;compare=inclusive;reduce=channel_and;store=mask;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.017000 | 0.116417 | 6.8480 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.223796 | 0.125933 | 0.5627 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.024329 | 0.025013 | 1.0281 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003817 | 0.003725 | 0.9760 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003567 | 0.003533 | 0.9907 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010442 | 0.010683 | 1.0231 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.077529 | 0.078133 | 1.0078 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.010471 | 0.013112 | 1.2523 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.010717 | 0.011742 | 1.0956 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.034042 | 0.035633 | 1.0468 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.024667 | 0.024596 | 0.9971 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003388 | 0.003383 | 0.9988 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003346 | 0.003400 | 1.0162 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010187 | 0.010167 | 0.9980 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000008 | 0.000001 | 0.1389 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000008 | 0.000001 | 0.1424 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000009 | 0.000001 | 0.1364 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000009 | 0.000001 | 0.1451 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000033 | 0.000015 | 0.4709 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000031 | 0.000015 | 0.4863 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000031 | 0.000015 | 0.4768 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000031 | 0.000015 | 0.4901 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.025179 | 0.024046 | 0.9550 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004237 | 0.003808 | 0.8987 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003958 | 0.003942 | 0.9958 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011363 | 0.010788 | 0.9494 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.037079 | 0.023875 | 0.6439 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.104596 | 0.209092 | 1.9990 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | neon | neon | mean_stddev:pass=two;load=neon_deinterleave;accumulate=f64;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.179337 | 0.142871 | 0.7967 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.045233 | 0.024100 | 0.5328 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.050629 | 0.035513 | 0.7014 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.050050 | 0.035617 | 0.7116 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038279 | 0.140075 | 3.6593 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.269767 | 0.219462 | 0.8135 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044896 | 0.033142 | 0.7382 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039462 | 0.030754 | 0.7793 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.113346 | 0.093200 | 0.8223 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.792871 | 0.665475 | 0.8393 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.122117 | 0.095683 | 0.7835 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.111208 | 0.091329 | 0.8212 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.381271 | 0.317892 | 0.8338 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.068025 | 0.055604 | 0.8174 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010562 | 0.007925 | 0.7503 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009475 | 0.007158 | 0.7555 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.032904 | 0.024683 | 0.7502 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.194575 | 0.152113 | 0.7818 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.030808 | 0.024654 | 0.8002 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.027454 | 0.022083 | 0.8044 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.093817 | 0.070971 | 0.7565 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.025117 | 0.021550 | 0.8580 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019842 | 0.010983 | 0.5535 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057183 | 0.028642 | 0.5009 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042071 | 0.024788 | 0.5892 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.058071 | 0.037975 | 0.6539 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042175 | 0.037650 | 0.8927 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.048012 | 0.031187 | 0.6496 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069333 | 0.045092 | 0.6504 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069454 | 0.057375 | 0.8261 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.086333 | 0.059833 | 0.6930 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.014425 | 0.019850 | 1.3761 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.031654 | 0.031604 | 0.9984 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.502692 | 0.312479 | 0.6216 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.124004 | 0.443608 | 0.3947 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 1.180092 | 0.452996 | 0.3839 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.119254 | 0.027617 | 0.2316 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.345017 | 0.249204 | 0.7223 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.343517 | 0.260462 | 0.7582 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.015004 | 0.015583 | 1.0386 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041621 | 0.019142 | 0.4599 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042000 | 0.019167 | 0.4563 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.015117 | 0.019142 | 1.2663 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.015058 | 0.015275 | 1.0144 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.020438 | 0.011000 | 0.5382 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059492 | 0.164983 | 2.7732 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057017 | 0.161237 | 2.8279 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.020004 | 0.260471 | 13.0208 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.020438 | 0.010913 | 0.5339 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.152246 | 0.158025 | 1.0380 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.151383 | 0.142146 | 0.9390 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005004 | 0.004783 | 0.9559 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.256604 | 0.107008 | 0.4170 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.115725 | 0.095462 | 0.8249 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.040425 | 0.039008 | 0.9650 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.280421 | 0.215112 | 0.7671 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044521 | 0.033237 | 0.7466 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039454 | 0.029687 | 0.7525 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.114883 | 0.090717 | 0.7896 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.747492 | 0.645838 | 0.8640 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.122542 | 0.095283 | 0.7776 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.111400 | 0.091204 | 0.8187 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.333204 | 0.312404 | 0.9376 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.071617 | 0.055042 | 0.7686 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010446 | 0.008050 | 0.7706 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009458 | 0.007100 | 0.7507 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.032888 | 0.024629 | 0.7489 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.200254 | 0.154692 | 0.7725 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.032717 | 0.024654 | 0.7536 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.028733 | 0.022358 | 0.7781 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.089704 | 0.071096 | 0.7926 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.104625 | 0.208863 | 1.9963 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0000 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.013446 | 0.040833 | 3.0369 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.587942 | 0.577729 | 0.9826 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.034329 | 0.033854 | 0.9862 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.071358 | 0.070196 | 0.9837 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.294567 | 0.289283 | 0.9821 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.313083 | 1.595454 | 0.6898 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.282108 | 0.125517 | 0.4449 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.269800 | 0.167558 | 0.6210 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.928250 | 0.620846 | 0.6688 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.101392 | 0.126767 | 1.2503 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.011413 | 0.010783 | 0.9449 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.006942 | 0.006829 | 0.9838 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.056200 | 0.029204 | 0.5196 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.667696 | 0.779129 | 0.4672 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.246813 | 0.091963 | 0.3726 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.220058 | 0.083350 | 0.3788 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.701263 | 0.369429 | 0.5268 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003654 | 0.003837 | 1.0502 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046804 | 0.019592 | 0.4186 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.080929 | 0.021704 | 0.2682 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.062579 | 0.019546 | 0.3123 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.062800 | 0.021758 | 0.3465 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.354658 | 0.229700 | 0.6477 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.728808 | 0.238979 | 0.3279 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.773760 | 1.006986 | 0.5677 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010455 | 0.009325 | 0.8919 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.809054 | 0.893679 | 0.4940 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 0.541721 | 0.220850 | 0.4077 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001602 | 0.004058 | 2.5322 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.289271 | 0.276071 | 0.9544 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.041833 | 0.042262 | 1.0103 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.040554 | 0.042658 | 1.0519 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.111954 | 0.117088 | 1.0459 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.067029 | 0.097792 | 1.4589 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.207154 | 0.298367 | 1.4403 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.267775 | 0.395688 | 1.4777 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.130808 | 0.123154 | 0.9415 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.142946 | 0.115054 | 0.8049 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.168338 | 0.163808 | 0.9731 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.068583 | 0.019729 | 0.2877 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.025562 | 0.016492 | 0.6451 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 27.001471 | 29.345192 | 1.0868 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 3.826221 | 4.200092 | 1.0977 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 3.779208 | 4.131488 | 1.0932 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 11.961367 | 12.471062 | 1.0426 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000153 | 0.000155 | 1.0164 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000163 | 0.000133 | 0.8163 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000090 | 0.000063 | 0.6959 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000143 | 0.000127 | 0.8896 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.060225 | 0.030042 | 0.4988 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.173558 | 0.134442 | 0.7746 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010415 | 0.010149 | 0.9744 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.106246 | 0.062492 | 0.5882 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.090181 | 0.047288 | 0.5244 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.044129 | 0.043067 | 0.9759 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.006858 | 0.006283 | 0.9162 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.006854 | 0.006317 | 0.9216 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.018587 | 0.018117 | 0.9747 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.026633 | 0.024617 | 0.9243 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.078363 | 0.084388 | 1.0769 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.106046 | 0.106667 | 1.0059 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.020696 | 0.019658 | 0.9499 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.027600 | 0.025425 | 0.9212 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000675 | 0.001242 | 1.8396 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;alpha=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.024871 | 0.018575 | 0.7469 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.080979 | 0.039350 | 0.4859 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.204096 | 0.203437 | 0.9968 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.030817 | 0.030788 | 0.9991 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031292 | 0.031288 | 0.9999 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.092337 | 0.092183 | 0.9983 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.030792 | 0.030788 | 0.9999 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.075892 | 0.056596 | 0.7457 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.139083 | 0.059488 | 0.4277 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;shuffle=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.015517 | 0.015508 | 0.9995 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_encode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.119525 | 0.070508 | 0.5899 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.081954 | 0.061050 | 0.7449 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;gray=neon;store=neon;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.038542 | 0.036979 | 0.9595 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.123408 | 0.070350 | 0.5701 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420sp_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.093742 | 0.068050 | 0.7259 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_decode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.109579 | 0.056725 | 0.5177 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.100250 | 0.066779 | 0.6661 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.331783 | 0.070675 | 0.2130 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.451562 | 0.041171 | 0.0912 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.190437 | 0.135329 | 0.7106 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.036767 | 0.021508 | 0.5850 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.036075 | 0.021579 | 0.5982 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.091546 | 0.063892 | 0.6979 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.096767 | 0.065175 | 0.6735 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.125271 | 0.085875 | 0.6855 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.090758 | 0.095713 | 1.0546 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.204225 | 0.161767 | 0.7921 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.039900 | 0.026025 | 0.6523 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.037012 | 0.025625 | 0.6923 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.094125 | 0.075083 | 0.7977 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.098538 | 0.065488 | 0.6646 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.129504 | 0.086429 | 0.6674 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.190392 | 0.583996 | 3.0673 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.031579 | 0.088183 | 2.7925 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.031029 | 0.085425 | 2.7531 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.081246 | 0.246854 | 3.0384 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.055912 | 0.064929 | 1.1613 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.167250 | 0.191092 | 1.1426 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.277050 | 0.242871 | 0.8766 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.089088 | 0.264275 | 2.9665 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.095967 | 0.274788 | 2.8634 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.115683 | 0.352096 | 3.0436 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.077733 | 0.064204 | 0.8260 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.346579 | 0.198304 | 0.5722 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.070900 | 0.028904 | 0.4077 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.070263 | 0.028154 | 0.4007 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.167729 | 0.085583 | 0.5102 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.112142 | 0.107729 | 0.9607 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.309100 | 0.321588 | 1.0404 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.379646 | 0.433387 | 1.1416 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.186492 | 0.095546 | 0.5123 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.197342 | 0.295875 | 1.4993 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.244033 | 0.127425 | 0.5222 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000126 | 0.000263 | 2.0825 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000117 | 0.000094 | 0.8071 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.001036 | 0.001003 | 0.9682 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000244 | 0.001015 | 4.1587 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000264 | 0.000673 | 2.5498 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.083867 | 0.998154 | 11.9017 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.018321 | 0.154938 | 8.4569 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.011583 | 0.150692 | 13.0094 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.035721 | 0.444571 | 12.4457 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000073 | 0.000065 | 0.9022 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0000 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000103 | 0.000073 | 0.7016 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.077842 | 0.043646 | 0.5607 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000030 | 0.000063 | 2.0680 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000003 | 0.000009 | 3.5000 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.260537 | 0.122258 | 0.4693 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.235100 | 0.185804 | 0.7903 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.033717 | 0.025917 | 0.7687 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.033621 | 0.025929 | 0.7712 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.099004 | 0.076679 | 0.7745 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.105238 | 0.082646 | 0.7853 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.142317 | 0.109967 | 0.7727 |  |
| MATCH_TEMPLATE | METHOD_0 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.449288 | 1.048450 | 0.7234 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.487704 | 1.067104 | 0.7173 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.376033 | 0.803712 | 0.5841 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.583967 | 0.948942 | 0.5991 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.418300 | 0.266392 | 0.6368 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.036331 | 0.036470 | 1.0038 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.327537 | 0.063033 | 0.1924 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.217713 | 0.155808 | 0.7157 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.371633 | 6.510717 | 2.7452 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.322429 | 0.739588 | 2.2938 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.494617 | 0.739187 | 1.4945 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.177433 | 3.256892 | 2.7661 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 4.285546 | 5.202267 | 1.2139 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.555133 | 0.759404 | 1.3680 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.732042 | 0.783154 | 1.0698 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.986958 | 2.295567 | 1.1553 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.093521 | 0.081996 | 0.8768 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.282492 | 0.250921 | 0.8882 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | continuous | 480x640 | 0.062208 | 0.057946 | 0.9315 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | roi | 479x641 | 0.060896 | 0.056488 | 0.9276 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.122575 | 0.082263 | 0.6711 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.018775 | 0.012379 | 0.6593 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.018917 | 0.012529 | 0.6623 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.058496 | 0.038842 | 0.6640 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.128033 | 0.100792 | 0.7872 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.124579 | 0.097158 | 0.7799 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | neon | neon | scharr3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.090258 | 0.110071 | 1.2195 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.254238 | 0.601133 | 2.3645 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.043521 | 0.093188 | 2.1412 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.039846 | 0.086979 | 2.1829 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.108937 | 0.245279 | 2.2516 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.075129 | 0.074321 | 0.9892 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.238954 | 0.215621 | 0.9024 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.320592 | 0.276675 | 0.8630 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.118388 | 0.263313 | 2.2242 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.122879 | 0.264054 | 2.1489 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.158558 | 0.352346 | 2.2222 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.544421 | 0.852842 | 1.5665 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 479x641 | 0.091467 | 0.115204 | 1.2595 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.085875 | 0.108333 | 1.2615 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 720x1280 | 0.245954 | 0.328887 | 1.3372 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 3 | continuous | 480x640 | 0.273492 | 0.319537 | 1.1684 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 4 | continuous | 480x640 | 0.363392 | 0.427287 | 1.1758 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | neon | neon | spatial_gradient3_u8c1:border=scalar;interior=neon;store=dx_s16+dy_s16;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.049600 | 0.034804 | 0.7017 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.124804 | 0.189829 | 1.5210 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.092367 | 0.121738 | 1.3180 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.066179 | 0.060117 | 0.9084 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.033758 | 0.033400 | 0.9894 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004867 | 0.004958 | 1.0189 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004858 | 0.004979 | 1.0248 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.014883 | 0.014942 | 1.0039 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.184987 | 0.170067 | 0.9193 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.444517 | 1.963075 | 4.4162 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.072504 | 0.299475 | 4.1304 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.071858 | 0.285521 | 3.9734 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.207454 | 0.879337 | 4.2387 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.012446 | 0.507433 | 0.5012 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 1.345850 | 0.705321 | 0.5241 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.543929 | 0.836962 | 0.5421 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.222092 | 0.754429 | 3.3969 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.340246 | 0.513558 | 1.5094 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 15.507621 | 6.675533 | 0.4305 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 2.298267 | 1.025342 | 0.4461 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.288117 | 1.028479 | 0.4495 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 6.864475 | 3.047958 | 0.4440 | Shared fixed coordinate block and U8 bilinear sampling path |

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
