# cvh vs OpenCV Benchmark Report (full)

Generated at (UTC): `2026-12-18 06:05:57Z`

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
- CPU: `Intel(R) Xeon(R) 6973P-C`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `8b100a290d6f50a32e35d359cf3a8464d433e813`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.csv`; metadata: `2026-12-18-p8-five-linux-x86-64-opencv-upstream-performance.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.8035`; median: `0.9359`.
- CVH faster: `133`; OpenCV faster or equal: `236`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.9628 | 0.9990 | 85 | 98 |
| imgproc | 186 | 0.6724 | 0.7050 | 48 | 138 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | CVH `~6.01x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~1.29x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.46x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~1.08x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | OpenCV `~1.03x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.57x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.37x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.41x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.10x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.9870 | OpenCV `1.01x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.9879 | OpenCV `1.01x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.9945 | OpenCV `1.01x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9934 | OpenCV `1.01x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 1.0440 | CVH `1.04x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.9877 | OpenCV `1.01x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.8090 | OpenCV `1.24x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.8804 | OpenCV `1.14x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3470 | OpenCV `2.88x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2508 | CVH `1.25x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.9849 | OpenCV `1.02x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 2.8496 | CVH `2.85x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.7687 | OpenCV `1.30x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 0.9984 | OpenCV `1.00x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.8111 | OpenCV `1.23x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.3883 | CVH `2.39x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 5.3111 | CVH `5.31x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 2.6257 | CVH `2.63x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 5.7420 | CVH `5.74x` |
| GEMM | gemm_nn, gemm_nn_packed_b | avx2 | avx2 | 10 | 6.0099 | CVH `6.01x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0766 | CVH `1.08x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0490 | CVH `1.05x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 1.6523 | CVH `1.65x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.4523 | OpenCV `2.21x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.7558 | OpenCV `1.32x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0164 | CVH `1.02x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.9803 | OpenCV `1.02x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0011 | CVH `1.00x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1126 | OpenCV `8.88x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.6396 | OpenCV `1.56x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.1643 | CVH `1.16x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.9868 | OpenCV `1.01x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.4007 | OpenCV `2.50x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.1185 | OpenCV `8.44x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9761 | OpenCV `1.02x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.6674 | OpenCV `1.50x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.6684 | OpenCV `1.50x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 3.8140 | CVH `3.81x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.9999 | OpenCV `1.00x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.4476 | OpenCV `2.23x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.6201 | OpenCV `1.61x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.6967 | CVH `1.70x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.8540 | OpenCV `1.17x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.7161 | OpenCV `1.40x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1782 | OpenCV `5.61x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3636 | OpenCV `2.75x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 0.9342 | OpenCV `1.07x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.1450 | CVH `1.14x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.0704 | CVH `1.07x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 1.0797 | CVH `1.08x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.7191 | OpenCV `1.39x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.9985 | OpenCV `1.00x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.2615 | OpenCV `3.82x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.9820 | OpenCV `1.02x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.3940 | OpenCV `2.54x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 4.1408 | CVH `4.14x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.8049 | CVH `1.80x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.7201 | OpenCV `1.39x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0151 | CVH `1.02x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4772 | OpenCV `2.10x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.5118 | OpenCV `1.95x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.4818 | OpenCV `2.08x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.4560 | OpenCV `2.19x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.3021 | OpenCV `3.31x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0441 | OpenCV `22.70x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.1882 | CVH `1.19x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.7445 | OpenCV `1.34x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.1751 | OpenCV `5.71x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.3636 | OpenCV `2.75x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 4.5650 | CVH `4.56x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.4423 | OpenCV `2.26x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 1.3027 | CVH `1.30x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4276 | OpenCV `2.34x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 0.7115 | OpenCV `1.41x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.6705 | OpenCV `1.49x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4245 | OpenCV `2.36x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7931 | OpenCV `1.26x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.6856 | CVH `1.69x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.7717 | OpenCV `1.30x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.7993 | OpenCV `1.25x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.8171 | OpenCV `1.22x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 5.1572 | CVH `5.16x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | opencv_ui, scalar | unknown | 17 | 0.2607 | OpenCV `3.84x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2318 | OpenCV `4.31x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0911 | OpenCV `10.98x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4409 | OpenCV `2.27x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8565 | OpenCV `1.17x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4375 | OpenCV `2.29x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.5398 | CVH `1.54x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7931 | OpenCV `1.26x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.9262 | OpenCV `1.08x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.6219 | CVH `1.62x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.8706 | CVH `1.87x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9994 | OpenCV `1.00x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.3937 | CVH `3.39x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.6033 | CVH `2.60x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 7.7941 | CVH `7.79x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.7107 | CVH `1.71x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 2.3444 | CVH `2.34x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7640 | OpenCV `1.31x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.0674 | OpenCV `14.84x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0900 | CVH `2.09x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.7333 | CVH `2.73x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.5045 | OpenCV `1.98x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5809 | OpenCV `1.72x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.1445 | OpenCV `6.92x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.9359 | OpenCV `1.07x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 7.9535 | CVH `7.95x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 1.4613 | CVH `1.46x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.4123 | OpenCV `2.43x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.8163 | OpenCV `1.23x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | opencv_ui, scalar | unknown | 10 | 0.5553 | OpenCV `1.80x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1431 | OpenCV `6.99x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7793 | OpenCV `1.28x` |
| SOBEL | derivative_convolve | opencv_ui, scalar | unknown | 6 | 0.1890 | OpenCV `5.29x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.2723 | OpenCV `3.67x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.4089 | CVH `1.41x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.9562 | CVH `1.96x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.1668 | CVH `1.17x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9091 | OpenCV `1.10x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.7142 | CVH `1.71x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.4031 | OpenCV `2.48x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.069406 | 0.068500 | 0.9870 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.840875 | 0.841558 | 1.0008 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118565 | 0.118426 | 0.9988 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118470 | 0.119879 | 1.0119 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.372112 | 0.373416 | 1.0035 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.583346 | 2.586163 | 1.0011 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.373674 | 0.373576 | 0.9997 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.372294 | 0.372500 | 1.0006 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.120786 | 1.124192 | 1.0030 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.209236 | 0.209623 | 1.0019 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009797 | 0.007583 | 0.7739 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.008292 | 0.008705 | 1.0499 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.069685 | 0.067014 | 0.9617 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.631688 | 0.632182 | 1.0008 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.070750 | 0.070859 | 1.0015 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.067150 | 0.068778 | 1.0242 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.278943 | 0.280077 | 1.0041 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070243 | 0.069855 | 0.9945 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.026717 | 0.026541 | 0.9934 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070807 | 0.073925 | 1.0440 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.069501 | 0.068645 | 0.9877 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.009655 | 0.007811 | 0.8090 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006112 | 0.005381 | 0.8804 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.495976 | 0.172081 | 0.3470 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.023965 | 0.029976 | 1.2508 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.155213 | 0.152871 | 0.9849 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.076317 | 0.217475 | 2.8496 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.004111 | 0.003160 | 0.7687 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.842973 | 0.843179 | 1.0002 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118103 | 0.118807 | 1.0060 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118724 | 0.119605 | 1.0074 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.372876 | 0.373768 | 1.0024 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.580023 | 2.582944 | 1.0011 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.373592 | 0.372299 | 0.9965 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.372932 | 0.372563 | 0.9990 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.124269 | 1.132699 | 1.0075 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.425433 | 0.429341 | 1.0092 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.063480 | 0.062488 | 0.9844 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.064208 | 0.064755 | 1.0085 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.191668 | 0.191249 | 0.9978 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.330035 | 1.300927 | 0.9781 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.194079 | 0.184072 | 0.9484 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.195754 | 0.195962 | 1.0011 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.572858 | 0.589463 | 1.0290 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.152448 | 0.123656 | 0.8111 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.026846 | 0.064116 | 2.3883 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011508 | 0.093559 | 8.1298 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.286084 | 0.719637 | 2.5155 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.012867 | 0.094257 | 7.3256 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.061364 | 0.161125 | 2.6257 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.062652 | 0.359745 | 5.7420 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.042288 | 0.242880 | 5.7435 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.326223 | 2.588467 | 7.9346 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.039669 | 0.200234 | 5.0476 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.022061 | 0.152056 | 6.8924 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.712751 | 19.924103 | 7.3446 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.042539 | 0.226844 | 5.3326 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.343133 | 2.096475 | 6.1098 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.040827 | 0.200175 | 4.9030 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.021449 | 0.117580 | 5.4818 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.730017 | 16.457105 | 6.0282 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000023 | 0.000025 | 1.0766 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.007305 | 0.007663 | 1.0490 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038023 | 0.062823 | 1.6523 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.599100 | 0.270960 | 0.4523 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.241255 | 0.182341 | 0.7558 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.138629 | 0.138610 | 0.9999 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006289 | 0.006295 | 1.0010 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006112 | 0.006162 | 1.0082 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.031455 | 0.033266 | 1.0576 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.349423 | 0.349752 | 1.0009 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.025550 | 0.025727 | 1.0069 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.025302 | 0.023458 | 0.9271 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.154703 | 0.152885 | 0.9883 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.138045 | 0.137506 | 0.9961 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006174 | 0.006186 | 1.0020 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006012 | 0.006127 | 1.0192 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.023923 | 0.023620 | 0.9874 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000011 | 0.000001 | 0.1221 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000012 | 0.000001 | 0.1061 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000012 | 0.000001 | 0.1086 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000011 | 0.000001 | 0.1143 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000034 | 0.000022 | 0.6394 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000034 | 0.000022 | 0.6393 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000032 | 0.000021 | 0.6403 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000033 | 0.000021 | 0.6395 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.046081 | 0.048683 | 1.0565 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005500 | 0.007056 | 1.2830 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005565 | 0.006836 | 1.2284 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.016084 | 0.017751 | 1.1036 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070496 | 0.069568 | 0.9868 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.438270 | 0.175593 | 0.4007 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 1.105212 | 0.130993 | 0.1185 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.072140 | 0.070413 | 0.9761 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.043054 | 0.028736 | 0.6674 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.043060 | 0.028781 | 0.6684 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.049216 | 0.187709 | 3.8140 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.842719 | 0.843650 | 1.0011 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118525 | 0.118149 | 0.9968 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.119052 | 0.119604 | 1.0046 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.372763 | 0.373165 | 1.0011 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.590595 | 2.583558 | 0.9973 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.372855 | 0.373533 | 1.0018 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.372796 | 0.372782 | 1.0000 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.123993 | 1.123439 | 0.9995 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.209879 | 0.209648 | 0.9989 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.020802 | 0.020717 | 0.9959 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.021430 | 0.021586 | 1.0073 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.075243 | 0.073940 | 0.9827 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.632431 | 0.633438 | 1.0016 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.074772 | 0.073480 | 0.9827 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.072616 | 0.074412 | 1.0247 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.279124 | 0.280023 | 1.0032 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.095715 | 0.047505 | 0.4963 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042773 | 0.013053 | 0.3052 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.099478 | 0.049332 | 0.4959 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.062187 | 0.025484 | 0.4098 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.085090 | 0.049170 | 0.5779 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.047105 | 0.021291 | 0.4520 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.110463 | 0.064034 | 0.5797 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.123915 | 0.070642 | 0.5701 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.116003 | 0.070941 | 0.6115 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.110370 | 0.080755 | 0.7317 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.013986 | 0.023730 | 1.6967 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.068545 | 0.058535 | 0.8540 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.534946 | 0.383084 | 0.7161 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 2.983839 | 0.547836 | 0.1836 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 3.439375 | 0.594610 | 0.1729 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.137549 | 0.033993 | 0.2471 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.190450 | 0.270571 | 0.2273 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.421253 | 0.360543 | 0.8559 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.070707 | 0.012273 | 0.1736 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041293 | 0.030207 | 0.7315 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042318 | 0.029965 | 0.7081 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.071836 | 0.027969 | 0.3893 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.070719 | 0.012197 | 0.1725 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.054058 | 0.011054 | 0.2045 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.060937 | 0.741154 | 12.1627 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057559 | 0.740030 | 12.8568 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059903 | 0.741146 | 12.3725 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.051912 | 0.010999 | 0.2119 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.220753 | 0.252753 | 1.1450 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.218590 | 0.233971 | 1.0704 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006627 | 0.007155 | 1.0797 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.450678 | 0.324075 | 0.7191 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.373950 | 0.373374 | 0.9985 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.261373 | 0.068341 | 0.2615 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.840781 | 0.842617 | 1.0022 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118227 | 0.118410 | 1.0015 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118582 | 0.119739 | 1.0098 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.373201 | 0.374538 | 1.0036 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.606670 | 2.605745 | 0.9996 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.372152 | 0.373856 | 1.0046 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.371659 | 0.372625 | 1.0026 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.122134 | 1.123551 | 1.0013 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.209879 | 0.209078 | 0.9962 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010642 | 0.007548 | 0.7093 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.008341 | 0.008783 | 1.0530 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.069793 | 0.067197 | 0.9628 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.630321 | 0.632027 | 1.0027 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.070803 | 0.069908 | 0.9874 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.066614 | 0.068539 | 1.0289 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.279396 | 0.279270 | 0.9995 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.444566 | 0.175167 | 0.3940 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000002 | 0.000009 | 4.1408 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.057938 | 0.104575 | 1.8049 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 1.257714 | 1.255857 | 0.9985 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.100643 | 0.086532 | 0.8598 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.125621 | 0.121322 | 0.9658 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.527313 | 0.517868 | 0.9821 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 7.310031 | 4.481248 | 0.6130 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.656003 | 0.284413 | 0.4336 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.706146 | 0.367276 | 0.5201 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 2.155959 | 2.240353 | 1.0391 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.224244 | 0.222589 | 0.9926 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.017841 | 0.017235 | 0.9660 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.018408 | 0.017750 | 0.9642 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.076118 | 0.066934 | 0.8793 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.673770 | 1.420174 | 0.5312 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.360717 | 0.146740 | 0.4068 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.383216 | 0.176638 | 0.4609 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.220379 | 0.672975 | 0.5514 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006378 | 0.006474 | 1.0151 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.052734 | 0.025164 | 0.4772 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.064515 | 0.033018 | 0.5118 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.054239 | 0.026130 | 0.4818 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.058718 | 0.026776 | 0.4560 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.945832 | 0.285773 | 0.3021 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 7.736307 | 0.340817 | 0.0441 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.026196 | 2.407609 | 1.1882 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.027516 | 0.020486 | 0.7445 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.954442 | 0.692362 | 0.1751 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 2.456753 | 0.893394 | 0.3636 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.002318 | 0.010580 | 4.5650 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 1.238154 | 0.335558 | 0.2710 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.186280 | 0.047983 | 0.2576 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.185581 | 0.046127 | 0.2486 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.550066 | 0.136299 | 0.2478 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.105408 | 0.132246 | 1.2546 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.296895 | 0.512646 | 1.7267 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.417657 | 0.875965 | 2.0973 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.540944 | 0.132333 | 0.2446 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.615222 | 0.146164 | 0.2376 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.743190 | 0.187452 | 0.2522 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.061103 | 0.079598 | 1.3027 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.051081 | 0.021841 | 0.4276 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 43.244878 | 31.327592 | 0.7244 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 6.404156 | 4.503034 | 0.7031 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 6.241185 | 4.411767 | 0.7069 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 19.090228 | 13.586320 | 0.7117 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000394 | 0.000218 | 0.5535 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000300 | 0.000245 | 0.8173 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000153 | 0.000130 | 0.8490 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000571 | 0.000300 | 0.5263 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.128100 | 0.054377 | 0.4245 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.359125 | 0.284813 | 0.7931 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.012268 | 0.020679 | 1.6856 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.250055 | 0.192962 | 0.7717 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.236891 | 0.189340 | 0.7993 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.146378 | 0.137050 | 0.9363 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.013225 | 0.009072 | 0.6860 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.012501 | 0.009163 | 0.7330 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.039789 | 0.032885 | 0.8265 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.065803 | 0.051554 | 0.7835 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.257347 | 0.249703 | 0.9703 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.342451 | 0.333212 | 0.9730 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.035168 | 0.025434 | 0.7232 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.066053 | 0.051516 | 0.7799 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000683 | 0.003524 | 5.1572 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.327287 | 0.039009 | 0.1192 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.201058 | 0.163653 | 0.8140 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.249367 | 0.538957 | 0.4314 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.181264 | 0.085771 | 0.4732 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.176600 | 0.076956 | 0.4358 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.564429 | 0.242293 | 0.4293 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.184212 | 0.082837 | 0.4497 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.682521 | 0.111597 | 0.1635 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.256366 | 0.248873 | 0.9708 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.151542 | 0.028282 | 0.1866 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 2.377743 | 0.150390 | 0.0632 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.643604 | 0.577403 | 0.8971 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.324111 | 0.077036 | 0.2377 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv420p:decode=opencv_ui;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.603083 | 0.087291 | 0.1447 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv420sp:decode=opencv_ui;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.577634 | 0.089039 | 0.1541 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv444:decode=opencv_ui;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.607267 | 0.154664 | 0.2547 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 3.249040 | 0.101650 | 0.0313 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.400863 | 0.092915 | 0.2318 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.400634 | 0.127544 | 0.0911 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.419610 | 0.205130 | 0.4889 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.067446 | 0.030974 | 0.4592 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.071661 | 0.027055 | 0.3775 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.172142 | 0.073174 | 0.4251 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.153511 | 0.064453 | 0.4199 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.208420 | 0.101148 | 0.4853 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.182421 | 0.156239 | 0.8565 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.418830 | 0.203518 | 0.4859 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.066475 | 0.031282 | 0.4706 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.068180 | 0.025919 | 0.3802 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.173248 | 0.070973 | 0.4097 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.156660 | 0.064052 | 0.4089 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.209475 | 0.100833 | 0.4814 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.439104 | 0.858215 | 1.9545 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.072209 | 0.123660 | 1.7125 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.072077 | 0.123868 | 1.7185 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.192868 | 0.366125 | 1.8983 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.099967 | 0.082117 | 0.8214 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.272260 | 0.300578 | 1.1040 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.355069 | 0.390093 | 1.0986 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.188822 | 0.356078 | 1.8858 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.199445 | 0.376766 | 1.8891 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.256067 | 0.495201 | 1.9339 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.103908 | 0.082407 | 0.7931 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.797152 | 0.807614 | 1.0131 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.133296 | 0.117042 | 0.8781 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.127144 | 0.112333 | 0.8835 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.375451 | 0.328556 | 0.8751 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.164165 | 0.143549 | 0.8744 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.435737 | 0.449428 | 1.0314 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.584212 | 0.655772 | 1.1225 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.376552 | 0.291026 | 0.7729 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.427475 | 0.421100 | 0.9851 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.514063 | 0.450392 | 0.8761 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000179 | 0.000291 | 1.6219 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000096 | 0.000180 | 1.8706 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.002409 | 0.002408 | 0.9994 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000333 | 0.001129 | 3.3937 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000317 | 0.000825 | 2.6033 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.418849 | 2.291087 | 5.4700 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.032162 | 0.340889 | 10.5993 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.031616 | 0.354923 | 11.2261 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.186067 | 1.054987 | 5.6699 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000054 | 0.000092 | 1.7107 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000012 | 2.3444 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000120 | 0.000091 | 0.7640 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.518931 | 0.034976 | 0.0674 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000049 | 0.000103 | 2.0900 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000006 | 0.000018 | 2.7333 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.500448 | 0.252475 | 0.5045 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.916016 | 0.532083 | 0.5809 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.132141 | 0.075532 | 0.5716 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.134942 | 0.076320 | 0.5656 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.398230 | 0.232031 | 0.5827 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.394980 | 0.231240 | 0.5854 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.512446 | 0.307519 | 0.6001 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.604801 | 1.795681 | 0.1425 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.675975 | 1.899008 | 0.1498 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.360002 | 1.641164 | 0.1328 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.834352 | 1.972011 | 0.1537 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.453052 | 0.424013 | 0.9359 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.009204 | 0.073208 | 7.9535 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.233990 | 0.341941 | 1.4613 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.653107 | 0.269261 | 0.4123 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 4.988020 | 6.382273 | 1.2795 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.690114 | 0.955468 | 1.3845 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.011337 | 0.961106 | 0.9503 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.418036 | 2.849631 | 1.1785 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 12.185740 | 6.923738 | 0.5682 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 1.699602 | 1.028487 | 0.6051 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.041656 | 1.055621 | 0.5170 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 5.468032 | 3.055582 | 0.5588 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.210147 | 0.125123 | 0.5954 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.747336 | 0.390250 | 0.5222 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.875507 | 0.280551 | 0.3204 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.923228 | 0.279918 | 0.3032 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.521547 | 0.355787 | 0.6822 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.070543 | 0.045584 | 0.6462 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.068962 | 0.044993 | 0.6524 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.247563 | 0.182392 | 0.7367 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.175903 | 0.113935 | 0.6477 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.176804 | 0.118886 | 0.6724 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.596810 | 0.085399 | 0.1431 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.699678 | 0.659520 | 0.9426 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.108161 | 0.095552 | 0.8834 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.109174 | 0.097429 | 0.8924 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.323739 | 0.283606 | 0.8760 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.189328 | 0.104474 | 0.5518 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.635481 | 0.338332 | 0.5324 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.847560 | 0.471278 | 0.5560 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.321420 | 0.285995 | 0.8898 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.338345 | 0.315584 | 0.9327 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.444230 | 0.415977 | 0.9364 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 3.919501 | 0.737579 | 0.1882 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.581353 | 0.093469 | 0.1608 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.581381 | 0.085807 | 0.1476 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 1.688322 | 0.307613 | 0.1822 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.388909 | 0.310915 | 0.2239 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.698999 | 0.425546 | 0.2505 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.261874 | 0.071298 | 0.2723 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.204430 | 0.288022 | 1.4089 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.173355 | 0.339124 | 1.9562 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.249870 | 0.249294 | 0.9977 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.137963 | 0.136151 | 0.9869 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006335 | 0.008077 | 1.2749 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006289 | 0.008793 | 1.3982 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.027447 | 0.033826 | 1.2324 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.566513 | 0.515010 | 0.9091 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.944311 | 4.528348 | 4.7954 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.156296 | 0.665243 | 4.2563 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.165735 | 0.690853 | 4.1684 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.421580 | 1.966727 | 4.6651 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 2.327075 | 0.847560 | 0.3642 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 2.627079 | 1.184394 | 0.4508 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 2.920987 | 1.728106 | 0.5916 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.464011 | 0.970223 | 2.0909 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.551764 | 0.874590 | 1.5851 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 28.791591 | 11.485810 | 0.3989 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 4.181507 | 1.735214 | 0.4150 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 4.346678 | 1.706861 | 0.3927 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 12.783546 | 5.190788 | 0.4061 | Shared fixed coordinate block and U8 bilinear sampling path |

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
