# cvh vs OpenCV 4.14.0-pre on Apple M5 · 2026-12-27

Generated at (UTC): `2026-12-27 13:24:36Z`

## Scope

- `cvh` is a pure header-only library; every CVH row enters through the public `cvh::headers` API.
- The benchmark uses product `Auto` dispatch with eligible specialized kernels, OpenCV UI and scalar fallbacks.
- Direct architecture-specific dispatch is allowed and recorded. `CVH algorithm`, `CVH dispatch`, `Observed ISA`, and stage-level `Kernel route` remain separate fields; unavailable ISA observation is reported as `unknown` rather than inferred from the host.
- Both libraries run on the same host with matching case parameters.
- Random fills use independent streams with matching distribution parameters.

## Comparison Model

| Layer | Current Implementation | Meaning in This Report |
| --- | --- | --- |
| Public candidate | `cvh::headers` | Runtime mode is recorded by the implementation label (`cvh_auto`, `cvh_ui`, or `cvh_scalar`) |
| Vector dialect | OpenCV Universal Intrinsics | Portable UI kernels selected by the compiler and intrinsics layer |
| Public fallback | Header-only scalar or generic fast path | Separate algorithm and dispatch fields |
| Reference | Upstream OpenCV `core` / `imgproc` | Matching dimensions, borders, parameters and thread setting |

## Run Configuration

- Profile: `full`
- CVH implementation: `cvh_auto`
- Sampling: `warmup=2, iters=10, repeats=5`
- Threads: `1`
- OpenMP: `dynamic=false, proc_bind=close`
- Host: `Darwin arm64`
- CPU: `Apple M5`
- Compiler: `Apple clang version 21.0.0 (clang-2100.5.3.3)`
- Build type: `Release`
- CVH commit: `734541064ff85540b724a2a0535fb7a2917bf916`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- The [summary CSV](2026-12-27-apple-m5-auto-opencv-upstream-performance.csv) uses the median of three OpenCV/cvh ratios per case. Both timings come from the same run, identified by `source_run`. The [metadata](2026-12-27-apple-m5-auto-opencv-upstream-performance.meta.json) lists all three timestamps.

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `1.0317`; median: `0.9019`.
- CVH faster: `127`; OpenCV faster or equal: `242`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.9577 | 0.8294 | 48 | 135 |
| imgproc | 186 | 1.1101 | 0.9701 | 79 | 107 |

## CVH Dispatch Route Overview

Each operator summarizes the recorded algorithm, dispatch and observed ISA. The detailed tables include the kernel route for each case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.7680 | OpenCV `1.30x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.7843 | OpenCV `1.27x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.7288 | OpenCV `1.37x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.4557 | OpenCV `2.19x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.7105 | OpenCV `1.41x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.7331 | OpenCV `1.36x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.8433 | OpenCV `1.19x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7518 | OpenCV `1.33x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.6314 | OpenCV `1.58x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2202 | CVH `1.22x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.6015 | OpenCV `1.66x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 0.9904 | OpenCV `1.01x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0004 | CVH `1.00x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 1.0669 | CVH `1.07x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.4819 | OpenCV `2.08x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 4.8132 | CVH `4.81x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 5.9184 | CVH `5.92x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 0.9956 | OpenCV `1.00x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 7.7892 | CVH `7.79x` |
| GEMM | gemm_nn, gemm_nn_packed_b | sme | sme | 10 | 1.8911 | CVH `1.89x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.8055 | CVH `1.81x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 5.1779 | CVH `5.18x` |
| IN_RANGE | phase1_public_header | neon | neon | 1 | 6.9511 | CVH `6.95x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.5790 | OpenCV `1.73x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9678 | OpenCV `1.03x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.9723 | OpenCV `1.03x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9858 | OpenCV `1.01x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1276 | OpenCV `7.84x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.5602 | OpenCV `1.78x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9874 | OpenCV `1.01x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.6487 | OpenCV `1.54x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 1.9989 | CVH `2.00x` |
| MEAN_STD_DEV | phase1_public_header | neon | neon | 1 | 0.7954 | OpenCV `1.26x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.6458 | OpenCV `1.55x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.7162 | OpenCV `1.40x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.7137 | OpenCV `1.40x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 6.0023 | CVH `6.00x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.7926 | OpenCV `1.26x` |
| NORM | phase1_public_header | neon | neon | 6 | 0.6578 | OpenCV `1.52x` |
| NORMALIZE | phase1_public_header | neon, opencv_ui | neon, unknown | 4 | 0.7019 | OpenCV `1.42x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 0.9093 | OpenCV `1.10x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9977 | OpenCV `1.00x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.6003 | OpenCV `1.67x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.3887 | OpenCV `2.57x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.5006 | OpenCV `2.00x` |
| REDUCE | phase1_public_header | neon, opencv_ui | neon, unknown | 10 | 1.2933 | CVH `1.29x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.0447 | CVH `1.04x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9620 | OpenCV `1.04x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9765 | OpenCV `1.02x` |
| ROTATE | phase1_public_header | neon | neon | 1 | 1.5439 | CVH `1.54x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.8186 | OpenCV `1.22x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9696 | OpenCV `1.03x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.7844 | OpenCV `1.27x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 1.9231 | CVH `1.92x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 1.0820 | CVH `1.08x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.2165 | CVH `1.22x` |
| TRANSPOSE | transpose_interleaved_c3, transpose_tiled | neon, opencv_ui | neon, unknown | 16 | 1.1731 | CVH `1.17x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0303 | CVH `1.03x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4351 | OpenCV `2.30x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.2681 | OpenCV `3.73x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.3135 | OpenCV `3.19x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.3463 | OpenCV `2.89x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.6507 | OpenCV `1.54x` |
| APPLY_COLOR_MAP | colormap_lut256 | scalar | unknown | 1 | 1.5980 | CVH `1.60x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.5535 | OpenCV `1.81x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8930 | OpenCV `1.12x` |
| BILATERAL_FILTER | bilateral_gray_d5_lut | scalar | unknown | 1 | 0.8434 | OpenCV `1.19x` |
| BLEND_LINEAR | phase1_public_header | opencv_ui | unknown | 1 | 0.9325 | OpenCV `1.07x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.4932 | CVH `2.49x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 1.0982 | CVH `1.10x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 0.2934 | OpenCV `3.41x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.6494 | OpenCV `1.54x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 5.2514 | CVH `5.25x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8376 | OpenCV `1.19x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4519 | OpenCV `2.21x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7966 | OpenCV `1.26x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9751 | OpenCV `1.03x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.5395 | OpenCV `1.85x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.5488 | OpenCV `1.82x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9550 | OpenCV `1.05x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 2.4231 | CVH `2.42x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | neon, opencv_ui, scalar | neon, unknown | 17 | 0.7856 | OpenCV `1.27x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | neon | neon | 1 | 0.7924 | OpenCV `1.26x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0849 | OpenCV `11.78x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6533 | OpenCV `1.53x` |
| EQUALIZE_HIST | phase1_public_header | opencv_ui | unknown | 1 | 1.0532 | CVH `1.05x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6440 | OpenCV `1.55x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 2.2222 | CVH `2.22x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7819 | OpenCV `1.28x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.6817 | OpenCV `1.47x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.1866 | CVH `2.19x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.8253 | OpenCV `1.21x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9653 | OpenCV `1.04x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 4.3652 | CVH `4.37x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.4225 | CVH `2.42x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.0442 | CVH `11.04x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.8944 | OpenCV `1.12x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.0917 | CVH `1.09x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7928 | OpenCV `1.26x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.5720 | OpenCV `1.75x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0134 | CVH `2.01x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 4.5837 | CVH `4.58x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4394 | OpenCV `2.28x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.7595 | OpenCV `1.32x` |
| MATCH_TEMPLATE | opencv_ui | opencv_ui | unknown | 4 | 0.6626 | OpenCV `1.51x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.5898 | OpenCV `1.70x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 1.0064 | CVH `1.01x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.1954 | OpenCV `5.12x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.7432 | OpenCV `1.35x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | neon, scalar | neon, unknown | 8 | 1.9449 | CVH `1.94x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | neon, opencv_ui, scalar | neon, unknown | 10 | 0.7818 | OpenCV `1.28x` |
| SCHARR | derivative3_direct | neon | neon | 1 | 1.2236 | CVH `1.22x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 1.6939 | CVH `1.69x` |
| SOBEL | derivative_convolve | neon | neon | 6 | 1.3110 | CVH `1.31x` |
| SPATIAL_GRADIENT | spatial_gradient3 | neon | neon | 1 | 0.6706 | OpenCV `1.49x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.5086 | CVH `1.51x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.3187 | CVH `1.32x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.9656 | OpenCV `1.04x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9064 | OpenCV `1.10x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 3.0402 | CVH `3.04x` |
| WARP_PERSPECTIVE | projective_c3_table | neon | neon | 4 | 1.3075 | CVH `1.31x` |

## Detailed Results

Some cases use fixed labels such as `headers_baseline` and `header_fastpath`. These labels alone cannot identify which instructions ran. Only `Observed ISA` reports direct ISA observations.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.032183 | 0.024717 | 0.7680 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.287692 | 0.238617 | 0.8294 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.046663 | 0.034500 | 0.7394 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.042629 | 0.032150 | 0.7542 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.122425 | 0.096129 | 0.7852 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.837079 | 0.676063 | 0.8076 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.127275 | 0.100063 | 0.7862 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.124308 | 0.100696 | 0.8101 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.353579 | 0.289162 | 0.8178 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.070896 | 0.055804 | 0.7871 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010412 | 0.007879 | 0.7567 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010050 | 0.007562 | 0.7525 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.030525 | 0.024688 | 0.8088 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.215967 | 0.167433 | 0.7753 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.033833 | 0.025683 | 0.7591 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.030250 | 0.024650 | 0.8149 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.095892 | 0.074092 | 0.7727 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033596 | 0.024483 | 0.7288 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034708 | 0.015817 | 0.4557 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033563 | 0.023846 | 0.7105 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033808 | 0.024783 | 0.7331 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.006683 | 0.005635 | 0.8433 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004733 | 0.003558 | 0.7518 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.164271 | 0.103725 | 0.6314 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.015762 | 0.019233 | 1.2202 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.107887 | 0.064892 | 0.6015 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.024196 | 0.023963 | 0.9904 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009579 | 0.009583 | 1.0004 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.294246 | 0.246321 | 0.8371 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044750 | 0.033021 | 0.7379 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.044171 | 0.033033 | 0.7479 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.122742 | 0.100379 | 0.8178 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.913471 | 0.765654 | 0.8382 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.132104 | 0.103913 | 0.7866 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.129983 | 0.108417 | 0.8341 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.368504 | 0.314708 | 0.8540 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.358742 | 0.504792 | 1.4071 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.055363 | 0.077650 | 1.4026 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.051133 | 0.072204 | 1.4121 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.153396 | 0.215650 | 1.4058 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.040600 | 1.459246 | 1.4023 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.159604 | 0.223513 | 1.4004 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.153388 | 0.223921 | 1.4598 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.458475 | 0.648133 | 1.4137 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.168583 | 0.081237 | 0.4819 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.016504 | 0.079438 | 4.8132 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003358 | 0.078604 | 23.4059 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.526750 | 0.227513 | 0.4319 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003371 | 0.069121 | 20.5058 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017000 | 0.016925 | 0.9956 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017175 | 0.133779 | 7.7892 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 128x128x128 | 0.005429 | 0.003642 | 0.6708 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x256x256 | 0.032675 | 0.025246 | 0.7726 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x32x256 | 0.007092 | 0.006025 | 0.8496 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 32x512x64 | 0.004837 | 0.125887 | 26.0233 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 512x512x512 | 0.185125 | 0.206417 | 1.1150 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 128x128x128 | 0.004171 | 0.003608 | 0.8651 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x256x256 | 0.028263 | 0.025575 | 0.9049 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x32x256 | 0.005738 | 0.005796 | 1.0102 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 32x512x64 | 0.002854 | 0.133950 | 46.9325 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 512x512x512 | 0.163083 | 0.201208 | 1.2338 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000008 | 1.0000 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003533 | 0.006379 | 1.8055 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.015342 | 0.079438 | 5.1779 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | neon | neon | inrange:bounds=scalar;type=u8c3;load=neon_deinterleave;compare=inclusive;reduce=channel_and;store=mask;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.017021 | 0.118313 | 6.9511 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.233850 | 0.135396 | 0.5790 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.027646 | 0.026742 | 0.9673 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003854 | 0.003846 | 0.9978 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004267 | 0.003942 | 0.9238 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011088 | 0.010908 | 0.9838 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.085675 | 0.084279 | 0.9837 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.012537 | 0.014113 | 1.1256 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.014621 | 0.012650 | 0.8652 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.041683 | 0.038888 | 0.9329 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.026175 | 0.026787 | 1.0234 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003596 | 0.003625 | 1.0081 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003925 | 0.003750 | 0.9554 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010887 | 0.010433 | 0.9583 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000009 | 0.000001 | 0.1261 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000010 | 0.000001 | 0.1270 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000009 | 0.000001 | 0.1288 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000010 | 0.000001 | 0.1284 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000030 | 0.000017 | 0.5667 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000029 | 0.000017 | 0.5775 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000030 | 0.000016 | 0.5464 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000030 | 0.000017 | 0.5509 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.027417 | 0.026400 | 0.9629 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004546 | 0.004100 | 0.9019 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004275 | 0.004683 | 1.0955 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.012283 | 0.012271 | 0.9990 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.036958 | 0.023975 | 0.6487 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.100950 | 0.201788 | 1.9989 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | neon | neon | mean_stddev:pass=two;load=neon_deinterleave;accumulate=f64;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.172900 | 0.137525 | 0.7954 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038396 | 0.024796 | 0.6458 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.048008 | 0.034383 | 0.7162 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.048012 | 0.034267 | 0.7137 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038579 | 0.231562 | 6.0023 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.272604 | 0.236488 | 0.8675 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.046537 | 0.033888 | 0.7282 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.042921 | 0.033004 | 0.7690 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.120463 | 0.100271 | 0.8324 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.865542 | 0.728592 | 0.8418 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.123658 | 0.100763 | 0.8148 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.127946 | 0.108700 | 0.8496 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.364729 | 0.306312 | 0.8398 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.068142 | 0.055279 | 0.8112 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010992 | 0.008204 | 0.7464 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010046 | 0.007550 | 0.7516 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.032904 | 0.024633 | 0.7486 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.214596 | 0.163396 | 0.7614 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.030896 | 0.024671 | 0.7985 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.030625 | 0.023771 | 0.7762 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.093708 | 0.071446 | 0.7624 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.025192 | 0.022008 | 0.8736 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019208 | 0.010446 | 0.5438 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059050 | 0.029542 | 0.5003 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041917 | 0.024796 | 0.5916 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.058262 | 0.037721 | 0.6474 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042125 | 0.037496 | 0.8901 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.048000 | 0.031338 | 0.6529 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069258 | 0.045083 | 0.6509 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069579 | 0.057317 | 0.8238 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.086262 | 0.059804 | 0.6933 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.022742 | 0.020679 | 0.9093 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.032850 | 0.032775 | 0.9977 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.502112 | 0.301429 | 0.6003 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.169746 | 0.460433 | 0.3936 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 1.228517 | 0.471496 | 0.3838 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.123788 | 0.028671 | 0.2316 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.345792 | 0.249112 | 0.7204 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.370638 | 0.278733 | 0.7520 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.014521 | 0.014633 | 1.0077 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.040446 | 0.018500 | 0.4574 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041604 | 0.019083 | 0.4587 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.014583 | 0.018571 | 1.2734 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.014525 | 0.014121 | 0.9722 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019746 | 0.010537 | 0.5337 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059733 | 0.162062 | 2.7131 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059088 | 0.295117 | 4.9946 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019954 | 0.260162 | 13.0380 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019733 | 0.010467 | 0.5304 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.155262 | 0.162200 | 1.0447 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.149033 | 0.143371 | 0.9620 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004971 | 0.004854 | 0.9765 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | neon | neon | rotate90_cw:transpose=neon;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.071612 | 0.110563 | 1.5439 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.117029 | 0.095800 | 0.8186 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.040188 | 0.038967 | 0.9696 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.287904 | 0.232175 | 0.8064 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.046654 | 0.034492 | 0.7393 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.044213 | 0.031808 | 0.7194 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.126667 | 0.100671 | 0.7948 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.872458 | 0.754133 | 0.8644 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.123317 | 0.097858 | 0.7936 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.129696 | 0.104696 | 0.8072 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.368000 | 0.298529 | 0.8112 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.068021 | 0.055333 | 0.8135 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010408 | 0.007879 | 0.7570 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010046 | 0.007558 | 0.7524 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.033417 | 0.024633 | 0.7372 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.217292 | 0.176467 | 0.8121 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.031000 | 0.024683 | 0.7962 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.030250 | 0.024675 | 0.8157 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.095417 | 0.071117 | 0.7453 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.104737 | 0.201421 | 1.9231 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0820 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.034375 | 0.041817 | 1.2165 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 1080x1920 | 0.636587 | 0.622588 | 0.9780 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 479x641 | 0.037212 | 0.036546 | 0.9821 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 480x640 | 0.077458 | 0.075675 | 0.9770 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 720x1280 | 0.292704 | 0.292387 | 0.9989 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 1080x1920 | 2.052392 | 1.954354 | 0.9522 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 479x641 | 0.111250 | 0.133813 | 1.2028 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.106913 | 0.162950 | 1.5241 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 720x1280 | 0.601838 | 0.652725 | 1.0846 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 1080x1920 | 0.105208 | 0.130375 | 1.2392 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 479x641 | 0.011887 | 0.011233 | 0.9450 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 480x640 | 0.007250 | 0.007525 | 1.0379 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 720x1280 | 0.059946 | 0.029529 | 0.4926 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 0.411475 | 0.759900 | 1.8468 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.059367 | 0.093296 | 1.5715 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.054663 | 0.091512 | 1.6741 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 0.163608 | 0.407463 | 2.4905 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003854 | 0.003971 | 1.0303 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046587 | 0.020271 | 0.4351 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.083904 | 0.022492 | 0.2681 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.064925 | 0.020354 | 0.3135 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.065204 | 0.022583 | 0.3463 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.353996 | 0.230350 | 0.6507 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | colormap_lut256 | scalar | unknown | colormap_lut256 | CV_8U | 1 | continuous | 480x640 | 0.149129 | 0.238313 | 1.5980 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.905783 | 1.054798 | 0.5535 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010443 | 0.009326 | 0.8930 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_gray_d5_lut | scalar | unknown | bilateral:disk13;weights=distance_lut | CV_8U | 1 | continuous | 480x640 | 1.142583 | 0.963617 | 0.8434 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | opencv_ui | unknown | blend:u8c3=opencv_ui;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.245463 | 0.228896 | 0.9325 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001688 | 0.004208 | 2.4932 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.285083 | 0.287858 | 1.0097 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.046475 | 0.046254 | 0.9952 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046396 | 0.046396 | 1.0000 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.123792 | 0.128287 | 1.0363 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.071283 | 0.105196 | 1.4757 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.208692 | 0.298367 | 1.4297 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.274146 | 0.396779 | 1.4473 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.125608 | 0.123504 | 0.9832 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.152596 | 0.127488 | 0.8355 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.182233 | 0.178025 | 0.9769 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.071125 | 0.020867 | 0.2934 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.027533 | 0.017879 | 0.6494 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 6.024829 | 31.606275 | 5.2460 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.854387 | 4.527333 | 5.2989 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.874304 | 4.624013 | 5.2888 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 2.581688 | 13.354742 | 5.1729 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000153 | 0.000156 | 1.0190 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000164 | 0.000132 | 0.8020 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000091 | 0.000062 | 0.6789 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000144 | 0.000127 | 0.8870 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.067358 | 0.030442 | 0.4519 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.175071 | 0.139458 | 0.7966 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010810 | 0.010541 | 0.9751 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.125087 | 0.067488 | 0.5395 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.087886 | 0.048236 | 0.5488 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.046000 | 0.044242 | 0.9618 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.007492 | 0.006929 | 0.9249 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.007629 | 0.006988 | 0.9159 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.020946 | 0.020421 | 0.9749 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.029413 | 0.026692 | 0.9075 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.087513 | 0.093912 | 1.0731 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.106658 | 0.106029 | 0.9941 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.021583 | 0.020517 | 0.9506 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.030858 | 0.027883 | 0.9036 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000650 | 0.001575 | 2.4231 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;alpha=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.026787 | 0.020058 | 0.7488 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.076967 | 0.043754 | 0.5685 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.228350 | 0.227562 | 0.9966 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.033800 | 0.033737 | 0.9982 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033721 | 0.033708 | 0.9996 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.101283 | 0.101075 | 0.9979 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.033821 | 0.032558 | 0.9627 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.078817 | 0.058704 | 0.7448 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | opencv_ui | unknown | cvtcolor_packed:reorder=opencv_ui;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.066363 | 0.063496 | 0.9568 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;shuffle=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.016688 | 0.016596 | 0.9945 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_encode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.137096 | 0.081017 | 0.5909 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.085054 | 0.063333 | 0.7446 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;gray=neon;store=neon;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.043283 | 0.041537 | 0.9597 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.128450 | 0.073000 | 0.5683 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420sp_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.100983 | 0.073087 | 0.7238 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_decode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.120842 | 0.058871 | 0.4872 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.106329 | 0.072042 | 0.6775 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | neon | neon | yuv420sp:two_plane=neon;rows=2;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.092179 | 0.073046 | 0.7924 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.504625 | 0.042842 | 0.0849 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.211338 | 0.148375 | 0.7021 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.041871 | 0.023375 | 0.5583 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.037675 | 0.022654 | 0.6013 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.098996 | 0.068800 | 0.6950 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.100492 | 0.068725 | 0.6839 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.130258 | 0.090404 | 0.6940 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.094483 | 0.099513 | 1.0532 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.208537 | 0.142754 | 0.6845 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.040725 | 0.024125 | 0.5924 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.043975 | 0.025846 | 0.5877 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.098429 | 0.065346 | 0.6639 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.101083 | 0.068450 | 0.6772 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.130104 | 0.086633 | 0.6659 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.196775 | 0.622008 | 3.1610 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.034771 | 0.093975 | 2.7027 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.037592 | 0.104842 | 2.7890 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.090267 | 0.277192 | 3.0708 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.060396 | 0.071329 | 1.1810 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.171012 | 0.194071 | 1.1348 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.221567 | 0.242296 | 1.0936 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.092183 | 0.276975 | 3.0046 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.090804 | 0.269333 | 2.9661 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.119925 | 0.368550 | 3.0732 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.080517 | 0.062954 | 0.7819 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.390012 | 0.219008 | 0.5615 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.077708 | 0.031912 | 0.4107 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.083471 | 0.033925 | 0.4064 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.184342 | 0.093929 | 0.5095 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.115983 | 0.116108 | 1.0011 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.312862 | 0.324971 | 1.0387 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.398663 | 0.425971 | 1.0685 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.193679 | 0.098000 | 0.5060 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 3 | roi | 479x641 | 0.216038 | 0.320329 | 1.4827 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.252992 | 0.137688 | 0.5442 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000125 | 0.000273 | 2.1866 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000112 | 0.000092 | 0.8253 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.001067 | 0.001030 | 0.9653 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000230 | 0.001006 | 4.3652 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000285 | 0.000690 | 2.4225 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.092654 | 1.086629 | 11.7278 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.019246 | 0.160683 | 8.3490 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.012662 | 0.167050 | 13.1925 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.040950 | 0.471638 | 11.5174 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000075 | 0.000067 | 0.8944 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0917 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000092 | 0.000073 | 0.7928 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.078150 | 0.044700 | 0.5720 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000032 | 0.000065 | 2.0134 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000002 | 0.000010 | 4.5837 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.273712 | 0.120258 | 0.4394 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.246446 | 0.185787 | 0.7539 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.037642 | 0.028575 | 0.7591 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.037163 | 0.028583 | 0.7691 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.113342 | 0.085788 | 0.7569 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.110271 | 0.082592 | 0.7490 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.148338 | 0.114079 | 0.7691 |  |
| MATCH_TEMPLATE | METHOD_0 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.562067 | 1.165508 | 0.7461 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.650892 | 1.155058 | 0.6997 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.405650 | 0.826088 | 0.5877 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.648496 | 1.035896 | 0.6284 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.469554 | 0.276933 | 0.5898 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.037689 | 0.037930 | 1.0064 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.335413 | 0.065550 | 0.1954 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.219708 | 0.163288 | 0.7432 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 2.518708 | 7.273504 | 2.8878 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.334867 | 0.775617 | 2.3162 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 0.519917 | 0.828771 | 1.5940 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 1.247075 | 2.581917 | 2.0704 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 3.379958 | 7.346675 | 2.1736 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.424617 | 0.794208 | 1.8704 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.598129 | 0.800167 | 1.3378 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 1.537562 | 2.622362 | 1.7055 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.102367 | 0.089487 | 0.8742 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.302571 | 0.279379 | 0.9234 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | continuous | 480x640 | 0.069717 | 0.065150 | 0.9345 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | roi | 479x641 | 0.066638 | 0.062108 | 0.9320 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.133458 | 0.091642 | 0.6867 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.020704 | 0.014042 | 0.6782 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.020396 | 0.013392 | 0.6566 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.063096 | 0.040275 | 0.6383 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.146812 | 0.115267 | 0.7851 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.132308 | 0.104821 | 0.7922 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | neon | neon | scharr3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.093396 | 0.114275 | 1.2236 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.264483 | 0.659908 | 2.4951 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.043575 | 0.090842 | 2.0847 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.048783 | 0.103429 | 2.1202 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.120721 | 0.272708 | 2.2590 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.082683 | 0.081592 | 0.9868 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.247929 | 0.225163 | 0.9082 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.350571 | 0.279267 | 0.7966 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.123338 | 0.273012 | 2.2135 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.123917 | 0.273288 | 2.2054 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.163850 | 0.367050 | 2.2402 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.595450 | 1.040004 | 1.7466 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 479x641 | 0.094867 | 0.119500 | 1.2597 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.104737 | 0.131496 | 1.2555 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 720x1280 | 0.267221 | 0.346463 | 1.2965 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 3 | continuous | 480x640 | 0.283838 | 0.332583 | 1.1717 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 4 | continuous | 480x640 | 0.368629 | 0.446100 | 1.2102 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | neon | neon | spatial_gradient3_u8c1:border=scalar;interior=neon;store=dx_s16+dy_s16;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.053721 | 0.036025 | 0.6706 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.125254 | 0.188963 | 1.5086 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.100879 | 0.133033 | 1.3187 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.076075 | 0.066625 | 0.8758 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.037304 | 0.037275 | 0.9992 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005375 | 0.005412 | 1.0070 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005333 | 0.005375 | 1.0078 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.016183 | 0.015300 | 0.9454 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.184812 | 0.167513 | 0.9064 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.485058 | 2.132971 | 4.3973 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.082129 | 0.322258 | 3.9238 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.078904 | 0.307642 | 3.8989 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.227846 | 0.961442 | 4.2197 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.133121 | 0.514062 | 3.8616 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.391771 | 0.748729 | 1.9111 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.523721 | 0.813288 | 1.5529 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.220533 | 0.815075 | 3.6959 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.290654 | 0.536367 | 1.8454 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 1080x1920 | 5.687804 | 7.283967 | 1.2806 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 479x641 | 0.820096 | 1.098342 | 1.3393 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 480x640 | 0.840938 | 1.096392 | 1.3038 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 720x1280 | 2.493362 | 3.258471 | 1.3069 | Projective U8 C3 sampling with exact bilinear table |

## Unsupported Cases

| Suite | Op | Variant | Shape | Status | Note |
| --- | --- | --- | --- | --- | --- |
| imgproc | CVTCOLOR | BGR2NV12_u8 | 480x640 | UNSUPPORTED | upstream OpenCV has NV12 decode but no single-call BGR-to-NV12 encoder |

## Notes

- Ratios use `OpenCV time / CVH time`: values above `1` mean CVH is faster, and values below `1` mean OpenCV is faster.
- Table timings use the minimum per-iteration time across repeats to reduce system-noise effects; this report is not a cross-machine ranking.
- Mat cases compare matching allocation/reuse semantics; imgproc cases align input dimensions, types, kernels, borders, and primary parameters.
- Historical CSV files without `algorithm_path`, `isa_observed`, or `kernel_route` remain renderable: their old dispatch label is used as the algorithm and stage-route fallback, and ISA is shown as `unknown`.
- `headers_baseline` and `header_fastpath` both refer to the public header target.
- Raw CSV and metadata files are reproducible run artifacts; date-named Markdown files are milestone snapshots.
