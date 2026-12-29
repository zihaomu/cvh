# cvh vs OpenCV 4.14.0-pre on Apple M5 · 2026-12-29

Generated at (UTC): `2026-12-29 10:10:45Z`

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
- CVH commit: `7106b4d99eb2831b8705293f7aebc7b2aab490f7`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- The [summary CSV](2026-12-29-apple-m5-auto-opencv-upstream-performance.csv) uses the median of three OpenCV/cvh ratios per case. Both timings come from the same run, identified by `source_run`. The [metadata](2026-12-29-apple-m5-auto-opencv-upstream-performance.meta.json) lists all three timestamps.

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `1.0237`; median: `0.8919`.
- CVH faster: `134`; OpenCV faster or equal: `235`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.9449 | 0.8419 | 49 | 134 |
| imgproc | 186 | 1.1075 | 0.9757 | 85 | 101 |

## CVH Dispatch Route Overview

Each operator summarizes the recorded algorithm, dispatch and observed ISA. The detailed tables include the kernel route for each case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.7677 | OpenCV `1.30x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.7868 | OpenCV `1.27x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.6846 | OpenCV `1.46x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.4625 | OpenCV `2.16x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.7157 | OpenCV `1.40x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.7139 | OpenCV `1.40x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.9719 | OpenCV `1.03x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7438 | OpenCV `1.34x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.5117 | OpenCV `1.95x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2299 | CVH `1.23x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.6055 | OpenCV `1.65x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 0.9904 | OpenCV `1.01x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.9983 | OpenCV `1.00x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 1.0793 | CVH `1.08x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.4635 | OpenCV `2.16x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.7863 | CVH `2.79x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 6.1137 | CVH `6.11x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 0.9689 | OpenCV `1.03x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 7.8211 | CVH `7.82x` |
| GEMM | gemm_nn, gemm_nn_packed_b | sme | sme | 10 | 2.0488 | CVH `2.05x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.7934 | CVH `1.79x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 3.0417 | CVH `3.04x` |
| IN_RANGE | phase1_public_header | neon | neon | 1 | 6.8299 | CVH `6.83x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.5818 | OpenCV `1.72x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9400 | OpenCV `1.06x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.8724 | OpenCV `1.15x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9076 | OpenCV `1.10x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1387 | OpenCV `7.21x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.5478 | OpenCV `1.83x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9736 | OpenCV `1.03x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.6234 | OpenCV `1.60x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 2.0834 | CVH `2.08x` |
| MEAN_STD_DEV | phase1_public_header | neon | neon | 1 | 0.7956 | OpenCV `1.26x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.5318 | OpenCV `1.88x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.7119 | OpenCV `1.40x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.7151 | OpenCV `1.40x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 3.6194 | CVH `3.62x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.8004 | OpenCV `1.25x` |
| NORM | phase1_public_header | neon | neon | 6 | 0.6623 | OpenCV `1.51x` |
| NORMALIZE | phase1_public_header | neon, opencv_ui | neon, unknown | 4 | 0.7029 | OpenCV `1.42x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 0.9067 | OpenCV `1.10x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9978 | OpenCV `1.00x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.6303 | OpenCV `1.59x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.3866 | OpenCV `2.59x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.4961 | OpenCV `2.02x` |
| REDUCE | phase1_public_header | neon, opencv_ui | neon, unknown | 10 | 1.2177 | CVH `1.22x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.0470 | CVH `1.05x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9290 | OpenCV `1.08x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9198 | OpenCV `1.09x` |
| ROTATE | phase1_public_header | neon | neon | 1 | 1.5198 | CVH `1.52x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.8158 | OpenCV `1.23x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9724 | OpenCV `1.03x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.7848 | OpenCV `1.27x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 2.0817 | CVH `2.08x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 1.0820 | CVH `1.08x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.2320 | CVH `1.23x` |
| TRANSPOSE | transpose_interleaved_c3, transpose_tiled | neon, opencv_ui | neon, unknown | 16 | 1.1359 | CVH `1.14x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0437 | CVH `1.04x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4381 | OpenCV `2.28x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.2677 | OpenCV `3.74x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.3150 | OpenCV `3.17x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.3480 | OpenCV `2.87x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.6677 | OpenCV `1.50x` |
| APPLY_COLOR_MAP | colormap_lut256 | scalar | unknown | 1 | 1.5993 | CVH `1.60x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.5492 | OpenCV `1.82x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8669 | OpenCV `1.15x` |
| BILATERAL_FILTER | bilateral_gray_d5_lut | scalar | unknown | 1 | 0.8367 | OpenCV `1.20x` |
| BLEND_LINEAR | phase1_public_header | opencv_ui | unknown | 1 | 0.9263 | OpenCV `1.08x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.5351 | CVH `2.54x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 1.1031 | CVH `1.10x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 0.2888 | OpenCV `3.46x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.6458 | OpenCV `1.55x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 5.3111 | CVH `5.31x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8356 | OpenCV `1.20x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4874 | OpenCV `2.05x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7694 | OpenCV `1.30x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9743 | OpenCV `1.03x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.5414 | OpenCV `1.85x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.5684 | OpenCV `1.76x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9596 | OpenCV `1.04x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 2.3683 | CVH `2.37x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | neon, opencv_ui, scalar | neon, unknown | 17 | 0.7870 | OpenCV `1.27x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | neon | neon | 1 | 0.8157 | OpenCV `1.23x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0871 | OpenCV `11.48x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6512 | OpenCV `1.54x` |
| EQUALIZE_HIST | phase1_public_header | opencv_ui | unknown | 1 | 1.0524 | CVH `1.05x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6540 | OpenCV `1.53x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 2.2134 | CVH `2.21x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.8325 | OpenCV `1.20x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.6807 | OpenCV `1.47x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.1109 | CVH `2.11x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.7847 | OpenCV `1.27x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9645 | OpenCV `1.04x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 4.2260 | CVH `4.23x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.4371 | CVH `2.44x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.2174 | CVH `11.22x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.9696 | OpenCV `1.03x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.0917 | CVH `1.09x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7052 | OpenCV `1.42x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.5601 | OpenCV `1.79x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.7445 | CVH `1.74x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 3.8320 | CVH `3.83x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4427 | OpenCV `2.26x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.7727 | OpenCV `1.29x` |
| MATCH_TEMPLATE | opencv_ui | opencv_ui | unknown | 4 | 0.6638 | OpenCV `1.51x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.5896 | OpenCV `1.70x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 1.0026 | CVH `1.00x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.1957 | OpenCV `5.11x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.7355 | OpenCV `1.36x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | neon, scalar | neon, unknown | 8 | 1.8679 | CVH `1.87x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | neon, opencv_ui, scalar | neon, unknown | 10 | 0.7774 | OpenCV `1.29x` |
| SCHARR | derivative3_direct | neon | neon | 1 | 1.1996 | CVH `1.20x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 1.6986 | CVH `1.70x` |
| SOBEL | derivative_convolve | neon | neon | 6 | 1.2830 | CVH `1.28x` |
| SPATIAL_GRADIENT | spatial_gradient3 | neon | neon | 1 | 0.6759 | OpenCV `1.48x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.4996 | CVH `1.50x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.3180 | CVH `1.32x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.9727 | OpenCV `1.03x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9205 | OpenCV `1.09x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 3.0476 | CVH `3.05x` |
| WARP_PERSPECTIVE | projective_c3_table | neon | neon | 4 | 1.3036 | CVH `1.30x` |

## Detailed Results

Some cases use fixed labels such as `headers_baseline` and `header_fastpath`. These labels alone cannot identify which instructions ran. Only `Observed ISA` reports direct ISA observations.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.032229 | 0.024742 | 0.7677 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.283575 | 0.228021 | 0.8041 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044775 | 0.032183 | 0.7188 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.044371 | 0.033071 | 0.7453 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.124521 | 0.098283 | 0.7893 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.885000 | 0.745425 | 0.8423 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.127263 | 0.101800 | 0.7999 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.120188 | 0.095988 | 0.7986 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.363796 | 0.305521 | 0.8398 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.067229 | 0.053400 | 0.7943 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010412 | 0.007879 | 0.7567 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010050 | 0.007575 | 0.7537 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.029479 | 0.023604 | 0.8007 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.208042 | 0.163504 | 0.7859 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.033683 | 0.025717 | 0.7635 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.028471 | 0.023808 | 0.8362 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.096158 | 0.074117 | 0.7708 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034729 | 0.023775 | 0.6846 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034079 | 0.015762 | 0.4625 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034825 | 0.024925 | 0.7157 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034850 | 0.024879 | 0.7139 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.005809 | 0.005645 | 0.9719 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004879 | 0.003629 | 0.7438 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.163708 | 0.083767 | 0.5117 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.016237 | 0.019971 | 1.2299 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.111842 | 0.067721 | 0.6055 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.025092 | 0.024850 | 0.9904 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009562 | 0.009546 | 0.9983 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.282954 | 0.240825 | 0.8511 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044713 | 0.033087 | 0.7400 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.042558 | 0.031867 | 0.7488 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.128308 | 0.108100 | 0.8425 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.854029 | 0.722963 | 0.8465 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.125512 | 0.103871 | 0.8276 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.130150 | 0.112667 | 0.8657 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.366479 | 0.321462 | 0.8772 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.358158 | 0.503667 | 1.4063 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.055375 | 0.077662 | 1.4025 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.051121 | 0.071917 | 1.4068 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.159329 | 0.223629 | 1.4036 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.059446 | 1.516179 | 1.4311 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.159729 | 0.223513 | 1.3993 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.145958 | 0.219142 | 1.5014 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.476762 | 0.653225 | 1.3701 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.175471 | 0.081333 | 0.4635 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.016379 | 0.045637 | 2.7863 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003358 | 0.078729 | 23.4432 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.530500 | 0.229058 | 0.4318 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003492 | 0.078825 | 22.5756 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.018337 | 0.017767 | 0.9689 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017717 | 0.138563 | 7.8211 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 128x128x128 | 0.004750 | 0.003608 | 0.7597 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x256x256 | 0.027054 | 0.022925 | 0.8474 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x32x256 | 0.005650 | 0.005429 | 0.9609 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 32x512x64 | 0.004225 | 0.121242 | 28.6962 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 512x512x512 | 0.181167 | 0.191542 | 1.0573 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 128x128x128 | 0.003792 | 0.003625 | 0.9560 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x256x256 | 0.021962 | 0.022800 | 1.0381 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 256x32x256 | 0.004929 | 0.005492 | 1.1141 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 32x512x64 | 0.002425 | 0.121179 | 49.9708 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | sme | sme | gemm_nn:tile=32x32;b_panel=16;outer_product=fmopa | CV_32F | 1 | continuous | 512x512x512 | 0.155500 | 0.195459 | 1.2570 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000008 | 1.0000 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003833 | 0.006875 | 1.7934 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.015900 | 0.048363 | 3.0417 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | neon | neon | inrange:bounds=scalar;type=u8c3;load=neon_deinterleave;compare=inclusive;reduce=channel_and;store=mask;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.017629 | 0.120404 | 6.8299 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.232571 | 0.135317 | 0.5818 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.029183 | 0.029213 | 1.0010 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004146 | 0.003921 | 0.9457 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004608 | 0.004075 | 0.8843 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.012637 | 0.011787 | 0.9327 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.113408 | 0.086613 | 0.7637 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.013871 | 0.014229 | 1.0258 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.014150 | 0.012071 | 0.8531 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.042475 | 0.036821 | 0.8669 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.028896 | 0.026258 | 0.9087 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003596 | 0.003654 | 1.0162 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004237 | 0.003492 | 0.8240 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011950 | 0.010658 | 0.8919 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000009 | 0.000001 | 0.1423 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000009 | 0.000001 | 0.1354 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000009 | 0.000001 | 0.1256 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000009 | 0.000001 | 0.1530 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000030 | 0.000016 | 0.5450 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000029 | 0.000016 | 0.5640 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000028 | 0.000015 | 0.5427 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000029 | 0.000016 | 0.5400 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.025658 | 0.024704 | 0.9628 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004558 | 0.004142 | 0.9086 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004358 | 0.004437 | 1.0181 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011562 | 0.011663 | 1.0086 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038304 | 0.023879 | 0.6234 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.104688 | 0.218104 | 2.0834 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | neon | neon | mean_stddev:pass=two;load=neon_deinterleave;accumulate=f64;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.179396 | 0.142725 | 0.7956 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.040650 | 0.021617 | 0.5318 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.048163 | 0.034287 | 0.7119 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.049792 | 0.035608 | 0.7151 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038704 | 0.140088 | 3.6194 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.274771 | 0.236342 | 0.8601 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044667 | 0.032958 | 0.7379 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.042188 | 0.032325 | 0.7662 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.125742 | 0.105862 | 0.8419 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.834421 | 0.716467 | 0.8586 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.123992 | 0.101367 | 0.8175 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.121408 | 0.103779 | 0.8548 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.358892 | 0.318192 | 0.8866 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.065821 | 0.053638 | 0.8149 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010208 | 0.007592 | 0.7437 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010058 | 0.007592 | 0.7548 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.033379 | 0.024417 | 0.7315 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.207721 | 0.164908 | 0.7939 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.030937 | 0.024650 | 0.7968 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.029225 | 0.023779 | 0.8137 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.094912 | 0.071775 | 0.7562 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.025238 | 0.022050 | 0.8737 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019842 | 0.010833 | 0.5460 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057617 | 0.029538 | 0.5127 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041929 | 0.024788 | 0.5912 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057337 | 0.037675 | 0.6571 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.042013 | 0.037338 | 0.8887 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.048004 | 0.031454 | 0.6552 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069263 | 0.045121 | 0.6514 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.072008 | 0.059308 | 0.8236 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.089492 | 0.062142 | 0.6944 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.021883 | 0.019842 | 0.9067 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.034225 | 0.034150 | 0.9978 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.515688 | 0.325058 | 0.6303 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.171692 | 0.464388 | 0.3963 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 1.258600 | 0.474629 | 0.3771 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.123454 | 0.028533 | 0.2311 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.358129 | 0.251792 | 0.7031 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.370133 | 0.278104 | 0.7514 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.015196 | 0.015154 | 0.9973 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041371 | 0.019075 | 0.4611 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.041383 | 0.019175 | 0.4634 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.015058 | 0.019112 | 1.2692 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.015283 | 0.015517 | 1.0153 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.020454 | 0.010842 | 0.5300 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.061983 | 0.167738 | 2.7062 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.060617 | 0.160483 | 2.6475 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.020767 | 0.269775 | 12.9908 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.020458 | 0.010829 | 0.5293 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.155229 | 0.162529 | 1.0470 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.157037 | 0.145883 | 0.9290 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005142 | 0.004729 | 0.9198 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | neon | neon | rotate90_cw:transpose=neon;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.073762 | 0.112104 | 1.5198 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.122687 | 0.100083 | 0.8158 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.041688 | 0.040537 | 0.9724 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.274863 | 0.228167 | 0.8301 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044675 | 0.033075 | 0.7403 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.044192 | 0.031983 | 0.7237 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.127988 | 0.101617 | 0.7940 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.973908 | 0.765088 | 0.7856 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.127713 | 0.100208 | 0.7846 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.126533 | 0.101696 | 0.8037 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.363687 | 0.308354 | 0.8479 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.068221 | 0.055412 | 0.8123 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010454 | 0.007883 | 0.7541 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010054 | 0.007608 | 0.7567 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.031554 | 0.023787 | 0.7539 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.206950 | 0.160342 | 0.7748 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.031858 | 0.025517 | 0.8009 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.028437 | 0.023804 | 0.8371 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.131433 | 0.101146 | 0.7696 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.104746 | 0.218050 | 2.0817 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0820 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.034371 | 0.042346 | 1.2320 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 1080x1920 | 0.639525 | 0.647100 | 1.0118 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 479x641 | 0.035479 | 0.035179 | 0.9915 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 480x640 | 0.077308 | 0.076104 | 0.9844 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 720x1280 | 0.307454 | 0.302125 | 0.9827 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 1080x1920 | 2.090912 | 1.903762 | 0.9105 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 479x641 | 0.115767 | 0.130837 | 1.1302 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.124304 | 0.167992 | 1.3515 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=4x4;tail=scalar | CV_32F | 3 | continuous | 720x1280 | 0.643462 | 0.665517 | 1.0343 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 1080x1920 | 0.101271 | 0.125213 | 1.2364 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 479x641 | 0.011883 | 0.011071 | 0.9316 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 480x640 | 0.007325 | 0.007179 | 0.9801 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 720x1280 | 0.055267 | 0.028392 | 0.5137 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 0.545129 | 0.812308 | 1.4901 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.058392 | 0.091925 | 1.5743 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.053579 | 0.090242 | 1.6843 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | neon | neon | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 0.170625 | 0.409892 | 2.4023 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003913 | 0.004083 | 1.0437 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046675 | 0.020450 | 0.4381 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.083837 | 0.022446 | 0.2677 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.062579 | 0.019713 | 0.3150 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.064867 | 0.022575 | 0.3480 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.355617 | 0.237429 | 0.6677 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | colormap_lut256 | scalar | unknown | colormap_lut256 | CV_8U | 1 | continuous | 480x640 | 0.149392 | 0.238921 | 1.5993 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.938715 | 1.064760 | 0.5492 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010778 | 0.009343 | 0.8669 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_gray_d5_lut | scalar | unknown | bilateral:disk13;weights=distance_lut | CV_8U | 1 | continuous | 480x640 | 1.146000 | 0.958888 | 0.8367 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | opencv_ui | unknown | blend:u8c3=opencv_ui;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.238621 | 0.221025 | 0.9263 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001660 | 0.004208 | 2.5351 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.281325 | 0.287283 | 1.0212 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.045592 | 0.046021 | 1.0094 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.046350 | 0.046467 | 1.0025 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.119471 | 0.124721 | 1.0439 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.072337 | 0.105583 | 1.4596 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.211962 | 0.299229 | 1.4117 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.269171 | 0.398004 | 1.4786 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.131267 | 0.128250 | 0.9770 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.158654 | 0.133038 | 0.8385 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.173650 | 0.172046 | 0.9908 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.071233 | 0.020571 | 0.2888 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.026479 | 0.017100 | 0.6458 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 5.858029 | 31.762575 | 5.4221 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.848121 | 4.546750 | 5.3610 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.850371 | 4.442867 | 5.2246 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 2.667537 | 13.975663 | 5.2392 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000165 | 0.000169 | 1.0227 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000170 | 0.000136 | 0.7970 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000094 | 0.000063 | 0.6755 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000149 | 0.000132 | 0.8852 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.065662 | 0.032004 | 0.4874 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.181729 | 0.139817 | 0.7694 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010817 | 0.010539 | 0.9743 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.119946 | 0.064942 | 0.5414 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.088121 | 0.050087 | 0.5684 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.044025 | 0.044896 | 1.0198 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.007483 | 0.006879 | 0.9193 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.007654 | 0.006942 | 0.9069 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.020354 | 0.019646 | 0.9652 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.029700 | 0.026650 | 0.8973 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.079863 | 0.085933 | 1.0760 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.109333 | 0.112800 | 1.0317 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.022963 | 0.021408 | 0.9323 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.029354 | 0.026567 | 0.9050 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000679 | 0.001608 | 2.3683 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;alpha=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.026854 | 0.020025 | 0.7457 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.076746 | 0.043642 | 0.5687 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.227758 | 0.220446 | 0.9679 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.033717 | 0.033733 | 1.0005 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033692 | 0.033712 | 1.0006 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.101200 | 0.101121 | 0.9992 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.033737 | 0.033754 | 1.0005 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.078779 | 0.058746 | 0.7457 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | opencv_ui | unknown | cvtcolor_packed:reorder=opencv_ui;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.066421 | 0.065883 | 0.9919 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;shuffle=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.016688 | 0.016621 | 0.9960 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_encode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.131554 | 0.077892 | 0.5921 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.085054 | 0.063275 | 0.7439 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;gray=neon;store=neon;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.040042 | 0.038442 | 0.9600 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.128462 | 0.073046 | 0.5686 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420sp_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.105292 | 0.076438 | 0.7260 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_decode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.120754 | 0.058892 | 0.4877 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.113404 | 0.075004 | 0.6614 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | neon | neon | yuv420sp:two_plane=neon;rows=2;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.089896 | 0.073325 | 0.8157 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.503917 | 0.043879 | 0.0871 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.208967 | 0.147383 | 0.7053 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.040383 | 0.023792 | 0.5891 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.039217 | 0.023613 | 0.6021 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.105308 | 0.071700 | 0.6809 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.101342 | 0.068546 | 0.6764 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.136354 | 0.090279 | 0.6621 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.090862 | 0.095621 | 1.0524 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.216979 | 0.148612 | 0.6849 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.040346 | 0.023671 | 0.5867 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.039379 | 0.023783 | 0.6040 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.100150 | 0.068500 | 0.6840 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.100479 | 0.068463 | 0.6814 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.136125 | 0.094217 | 0.6921 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.196508 | 0.592888 | 3.0171 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.034537 | 0.094146 | 2.7259 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.034613 | 0.094500 | 2.7302 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.086875 | 0.266838 | 3.0715 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.060462 | 0.071679 | 1.1855 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.169625 | 0.192975 | 1.1377 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.220792 | 0.244233 | 1.1062 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.091921 | 0.275867 | 3.0011 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.093458 | 0.277075 | 2.9647 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.118983 | 0.366742 | 3.0823 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.081104 | 0.067517 | 0.8325 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.386338 | 0.227479 | 0.5888 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.078225 | 0.031725 | 0.4056 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.077246 | 0.030692 | 0.3973 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.183929 | 0.093679 | 0.5093 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.115629 | 0.114896 | 0.9937 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.327512 | 0.334546 | 1.0215 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.404463 | 0.427367 | 1.0566 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.192892 | 0.099058 | 0.5135 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 3 | roi | 479x641 | 0.214621 | 0.327925 | 1.5279 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | gauss5x5:ring=opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.251725 | 0.132146 | 0.5250 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000132 | 0.000278 | 2.1109 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000120 | 0.000094 | 0.7847 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.001103 | 0.001064 | 0.9645 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000251 | 0.001060 | 4.2260 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000285 | 0.000695 | 2.4371 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.093137 | 1.087283 | 11.6740 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.019987 | 0.161587 | 8.0844 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.012746 | 0.161267 | 12.6525 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.037812 | 0.501371 | 13.2594 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000069 | 0.000067 | 0.9696 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0917 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000105 | 0.000074 | 0.7052 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.080750 | 0.045225 | 0.5601 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000037 | 0.000065 | 1.7445 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000003 | 0.000010 | 3.8320 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.279321 | 0.123658 | 0.4427 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.247733 | 0.192729 | 0.7780 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.037550 | 0.028558 | 0.7605 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.037267 | 0.028587 | 0.7671 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.110092 | 0.086038 | 0.7815 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.109692 | 0.085750 | 0.7817 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.148592 | 0.114075 | 0.7677 |  |
| MATCH_TEMPLATE | METHOD_0 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.582592 | 1.163675 | 0.7353 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.653983 | 1.178283 | 0.7124 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.430063 | 0.833708 | 0.5830 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.648517 | 1.048162 | 0.6358 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.457442 | 0.269708 | 0.5896 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.037876 | 0.037975 | 1.0026 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.334462 | 0.065458 | 0.1957 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.219796 | 0.161667 | 0.7355 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 2.608575 | 6.578592 | 2.5219 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.331179 | 0.794467 | 2.3989 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 0.517050 | 0.831537 | 1.6082 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 1.235304 | 2.361775 | 1.9119 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 3.573275 | 6.813313 | 1.9067 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.479750 | 0.910900 | 1.8987 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.590067 | 0.800421 | 1.3565 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | neon | neon | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 1.528763 | 2.479954 | 1.6222 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.106763 | 0.093125 | 0.8723 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.294150 | 0.268208 | 0.9118 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | continuous | 480x640 | 0.069758 | 0.064958 | 0.9312 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | roi | 479x641 | 0.066675 | 0.061863 | 0.9278 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.135492 | 0.090446 | 0.6675 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.020721 | 0.013513 | 0.6521 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.020375 | 0.013471 | 0.6611 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.063467 | 0.041800 | 0.6586 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.138121 | 0.107992 | 0.7819 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.132196 | 0.104692 | 0.7919 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | neon | neon | scharr3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.099396 | 0.119233 | 1.1996 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.254750 | 0.639354 | 2.5097 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.045387 | 0.094525 | 2.0826 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.044296 | 0.094067 | 2.1236 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.116362 | 0.263079 | 2.2609 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.082133 | 0.081550 | 0.9929 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.239079 | 0.214567 | 0.8975 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.334058 | 0.276317 | 0.8272 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.122892 | 0.272979 | 2.2213 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.126125 | 0.273525 | 2.1687 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.163675 | 0.367279 | 2.2440 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.568200 | 0.861171 | 1.5156 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 479x641 | 0.094558 | 0.117358 | 1.2411 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.094708 | 0.117721 | 1.2430 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 720x1280 | 0.272971 | 0.358908 | 1.3148 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 3 | continuous | 480x640 | 0.281092 | 0.334146 | 1.1887 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 4 | continuous | 480x640 | 0.368337 | 0.449654 | 1.2208 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | neon | neon | spatial_gradient3_u8c1:border=scalar;interior=neon;store=dx_s16+dy_s16;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.053379 | 0.036079 | 0.6759 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.128650 | 0.192921 | 1.4996 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.100942 | 0.133046 | 1.3180 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.074762 | 0.066463 | 0.8890 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.037125 | 0.035904 | 0.9671 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005329 | 0.005404 | 1.0141 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005333 | 0.005437 | 1.0195 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.015513 | 0.015196 | 0.9796 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.187117 | 0.172250 | 0.9205 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.495404 | 2.202879 | 4.4466 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.085312 | 0.330175 | 3.8702 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.081883 | 0.307150 | 3.7511 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.219054 | 0.934846 | 4.2676 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.133167 | 0.526900 | 3.9567 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.393092 | 0.760754 | 1.9353 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.523000 | 0.814046 | 1.5565 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.220771 | 0.825075 | 3.7372 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.290125 | 0.536212 | 1.8482 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 1080x1920 | 5.768292 | 7.337125 | 1.2720 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 479x641 | 0.838592 | 1.126879 | 1.3438 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 480x640 | 0.813200 | 1.071592 | 1.3177 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | neon | neon | perspective:xy=scalar;sample=c3_neon;edge=scalar | CV_8U | 3 | continuous | 720x1280 | 2.583721 | 3.313221 | 1.2823 | Projective U8 C3 sampling with exact bilinear table |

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
