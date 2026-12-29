# cvh vs OpenCV 4.14.0-pre on AMD EPYC 9334 · 2026-12-29

Generated at (UTC): `2026-12-29 10:14:12Z`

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
- Host: `Linux x86_64`
- CPU: `AMD EPYC 9334 32-Core Processor`
- Compiler: `c++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`
- Build type: `Release`
- CVH commit: `7106b4d99eb2831b8705293f7aebc7b2aab490f7`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`
- The [summary CSV](2026-12-29-epyc-9334-auto-opencv-upstream-performance.csv) uses the median of three OpenCV/cvh ratios per case. Both timings come from the same run, identified by `source_run`. The [metadata](2026-12-29-epyc-9334-auto-opencv-upstream-performance.meta.json) lists all three timestamps.

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.8197`; median: `0.8539`.
- CVH faster: `109`; OpenCV faster or equal: `260`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.7673 | 0.8539 | 39 | 144 |
| imgproc | 186 | 0.8748 | 0.8479 | 70 | 116 |

## CVH Dispatch Route Overview

Each operator summarizes the recorded algorithm, dispatch and observed ISA. The detailed tables include the kernel route for each case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.8653 | OpenCV `1.16x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.8803 | OpenCV `1.14x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.8699 | OpenCV `1.15x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9191 | OpenCV `1.09x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.8059 | OpenCV `1.24x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.7984 | OpenCV `1.25x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 1.3737 | CVH `1.37x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 2.1977 | CVH `2.20x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3988 | OpenCV `2.51x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 0.1607 | OpenCV `6.22x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.2086 | OpenCV `4.79x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 0.8762 | OpenCV `1.14x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.3523 | OpenCV `2.84x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 0.5384 | OpenCV `1.86x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.2555 | OpenCV `3.91x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 1.3028 | CVH `1.30x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 4.1962 | CVH `4.20x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 0.8293 | OpenCV `1.21x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 0.5731 | OpenCV `1.74x` |
| GEMM | gemm_nn, gemm_nn_packed_b | avx2 | avx2 | 10 | 6.5898 | CVH `6.59x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0432 | CVH `1.04x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 0.3851 | OpenCV `2.60x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.3090 | OpenCV `3.24x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.2245 | OpenCV `4.46x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9977 | OpenCV `1.00x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.7317 | OpenCV `1.37x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9878 | OpenCV `1.01x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1303 | OpenCV `7.67x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.3557 | OpenCV `2.81x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.4749 | CVH `1.47x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.8736 | OpenCV `1.14x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.3154 | OpenCV `3.17x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.0792 | OpenCV `12.62x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.8744 | OpenCV `1.14x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.3520 | OpenCV `2.84x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.3529 | OpenCV `2.83x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 1.1659 | CVH `1.17x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.7359 | OpenCV `1.36x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.2735 | OpenCV `3.66x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.3271 | OpenCV `3.06x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.0340 | CVH `1.03x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.7505 | OpenCV `1.33x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.5574 | OpenCV `1.79x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1708 | OpenCV `5.86x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.2671 | OpenCV `3.74x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 0.6990 | OpenCV `1.43x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.8925 | OpenCV `1.12x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.8907 | OpenCV `1.12x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9131 | OpenCV `1.10x` |
| ROTATE | phase1_public_header | avx2 | avx2 | 1 | 1.0085 | CVH `1.01x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.4398 | OpenCV `2.27x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.1282 | OpenCV `7.80x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.8570 | OpenCV `1.17x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.3151 | OpenCV `3.17x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 3.3600 | CVH `3.36x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.9621 | CVH `1.96x` |
| TRANSPOSE | transpose_interleaved_c3, transpose_tiled | avx2, opencv_ui | avx2, unknown | 16 | 1.1967 | CVH `1.20x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 0.9885 | OpenCV `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.3565 | OpenCV `2.80x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.3616 | OpenCV `2.77x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.3561 | OpenCV `2.81x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.3684 | OpenCV `2.71x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 2.7200 | CVH `2.72x` |
| APPLY_COLOR_MAP | colormap_lut256 | scalar | unknown | 1 | 1.8370 | CVH `1.84x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.9979 | OpenCV `1.00x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.5597 | OpenCV `1.79x` |
| BILATERAL_FILTER | bilateral_gray_d5_lut | scalar | unknown | 1 | 0.3361 | OpenCV `2.98x` |
| BLEND_LINEAR | phase1_public_header | opencv_ui | unknown | 1 | 1.5488 | CVH `1.55x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 1.5681 | CVH `1.57x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.6178 | OpenCV `1.62x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 0.8250 | OpenCV `1.21x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4619 | OpenCV `2.17x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 6.7508 | CVH `6.75x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.2510 | OpenCV `3.98x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4316 | OpenCV `2.32x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 1.4170 | CVH `1.42x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.8704 | OpenCV `1.15x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.7864 | OpenCV `1.27x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.6254 | OpenCV `1.60x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.6452 | OpenCV `1.55x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 2.8196 | CVH `2.82x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | avx2, opencv_ui, scalar | avx2, unknown | 17 | 0.4304 | OpenCV `2.32x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | avx2 | avx2 | 1 | 1.2342 | CVH `1.23x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0647 | OpenCV `15.47x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.3950 | OpenCV `2.53x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8895 | OpenCV `1.12x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.3926 | OpenCV `2.55x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.1211 | CVH `1.12x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4611 | OpenCV `2.17x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | avx2, opencv_ui | avx2, unknown | 10 | 1.3725 | CVH `1.37x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.3952 | CVH `1.40x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.3722 | CVH `1.37x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9666 | OpenCV `1.03x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.1624 | CVH `3.16x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.1873 | CVH `2.19x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 30.8629 | CVH `30.86x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.1866 | CVH `1.19x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.7831 | CVH `1.78x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.6809 | OpenCV `1.47x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.0819 | OpenCV `12.20x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0674 | CVH `2.07x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.9500 | CVH `2.95x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4271 | OpenCV `2.34x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5209 | OpenCV `1.92x` |
| MATCH_TEMPLATE | correlation_four_columns | avx2 | avx2 | 4 | 0.9635 | OpenCV `1.04x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.3320 | OpenCV `3.01x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 6.3508 | CVH `6.35x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.9729 | OpenCV `1.03x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.5685 | OpenCV `1.76x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | avx2, scalar | avx2, unknown | 8 | 0.8962 | OpenCV `1.12x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | avx2, opencv_ui, scalar | avx2, unknown | 10 | 0.7310 | OpenCV `1.37x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1217 | OpenCV `8.22x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7383 | OpenCV `1.35x` |
| SOBEL | derivative_convolve | avx2 | avx2 | 6 | 1.6542 | CVH `1.65x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.3003 | OpenCV `3.33x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.4043 | CVH `1.40x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 0.9873 | OpenCV `1.01x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.1284 | CVH `1.13x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 1.4833 | CVH `1.48x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.9600 | CVH `1.96x` |
| WARP_PERSPECTIVE | projective_c3_table | avx2 | avx2 | 4 | 0.9277 | OpenCV `1.08x` |

## Detailed Results

Some cases use fixed labels such as `headers_baseline` and `header_fastpath`. These labels alone cannot identify which instructions ran. Only `Observed ISA` reports direct ISA observations.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034692 | 0.030018 | 0.8653 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.342801 | 0.308467 | 0.8998 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.042888 | 0.038104 | 0.8885 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.041739 | 0.037871 | 0.9073 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.127704 | 0.114964 | 0.9002 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.608262 | 1.518608 | 0.9443 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.128789 | 0.115670 | 0.8981 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.126436 | 0.115170 | 0.9109 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.561806 | 0.485694 | 0.8645 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.071026 | 0.061301 | 0.8631 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.011331 | 0.008916 | 0.7869 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010300 | 0.009091 | 0.8826 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.031586 | 0.027148 | 0.8595 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.213260 | 0.199770 | 0.9367 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.033421 | 0.027683 | 0.8283 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031608 | 0.027227 | 0.8614 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.095003 | 0.082227 | 0.8655 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031756 | 0.027624 | 0.8699 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.021135 | 0.019426 | 0.9191 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034117 | 0.027494 | 0.8059 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.034210 | 0.027313 | 0.7984 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.006705 | 0.009211 | 1.3737 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004743 | 0.010424 | 2.1977 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.399227 | 0.159198 | 0.3988 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.133679 | 0.021489 | 0.1607 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.256112 | 0.053426 | 0.2086 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.231087 | 0.202478 | 0.8762 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009126 | 0.003215 | 0.3523 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.418019 | 0.286211 | 0.6847 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.060825 | 0.036440 | 0.5991 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.060590 | 0.036453 | 0.6016 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.182886 | 0.110737 | 0.6055 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.600032 | 1.471492 | 0.9197 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.182244 | 0.110183 | 0.6046 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.183083 | 0.111756 | 0.6104 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.590018 | 0.459121 | 0.7781 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.731573 | 0.320568 | 0.4382 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.111741 | 0.047163 | 0.4221 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.108368 | 0.047653 | 0.4397 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.325074 | 0.143011 | 0.4399 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 2.205705 | 0.966929 | 0.4384 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.342367 | 0.142656 | 0.4167 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.324899 | 0.142800 | 0.4395 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.976966 | 0.429773 | 0.4399 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.554337 | 0.141658 | 0.2555 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.048178 | 0.062764 | 1.3028 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.013085 | 0.161078 | 12.3101 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.885605 | 0.431388 | 0.4871 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.013078 | 0.161142 | 12.3217 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.459630 | 0.381159 | 0.8293 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.460292 | 0.263801 | 0.5731 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.035117 | 0.320648 | 9.1309 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.275917 | 1.992808 | 7.2225 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.037981 | 0.190954 | 5.0276 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.018816 | 0.098326 | 5.2257 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.499145 | 16.976795 | 6.7930 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.035278 | 0.322616 | 9.1450 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.276912 | 1.442754 | 5.2101 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.037978 | 0.190908 | 5.0268 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.020101 | 0.162435 | 8.0810 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.494735 | 16.911296 | 6.7788 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000019 | 0.000019 | 1.0000 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005785 | 0.006035 | 1.0432 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.163384 | 0.062919 | 0.3851 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.576373 | 0.178128 | 0.3090 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.778064 | 0.174637 | 0.2245 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.041953 | 0.041999 | 1.0011 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005898 | 0.005753 | 0.9754 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005598 | 0.005776 | 1.0318 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.018657 | 0.018347 | 0.9834 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.157550 | 0.110718 | 0.7027 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.023035 | 0.017870 | 0.7758 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.022873 | 0.017252 | 0.7543 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.069722 | 0.048604 | 0.6971 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.041970 | 0.041622 | 0.9917 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005052 | 0.005172 | 1.0238 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005513 | 0.005162 | 0.9363 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.018390 | 0.018420 | 1.0016 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000016 | 0.000002 | 0.1270 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000017 | 0.000002 | 0.1231 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000016 | 0.000002 | 0.1291 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000016 | 0.000002 | 0.1429 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000041 | 0.000015 | 0.3580 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000041 | 0.000014 | 0.3510 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000041 | 0.000015 | 0.3597 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000041 | 0.000014 | 0.3542 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.022521 | 0.031712 | 1.4081 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004593 | 0.005656 | 1.2314 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003660 | 0.005735 | 1.5670 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.009516 | 0.016573 | 1.7416 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031446 | 0.027471 | 0.8736 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.755910 | 0.238418 | 0.3154 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 1.519040 | 0.120321 | 0.0792 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031524 | 0.027565 | 0.8744 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.067297 | 0.023691 | 0.3520 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.067026 | 0.023652 | 0.3529 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.162302 | 0.189225 | 1.1659 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.346219 | 0.286960 | 0.8288 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.042925 | 0.036322 | 0.8462 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.041704 | 0.036276 | 0.8698 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.127036 | 0.110571 | 0.8704 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.589183 | 1.412485 | 0.8888 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.128929 | 0.110096 | 0.8539 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.126628 | 0.110909 | 0.8759 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.558705 | 0.455680 | 0.8156 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.127096 | 0.079421 | 0.6249 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.019362 | 0.011604 | 0.5993 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.018631 | 0.012132 | 0.6512 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.055498 | 0.035795 | 0.6450 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.373545 | 0.246019 | 0.6586 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.058728 | 0.035984 | 0.6127 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.056648 | 0.035804 | 0.6320 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.169964 | 0.108855 | 0.6405 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.118713 | 0.024474 | 0.2062 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.040518 | 0.012269 | 0.3028 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.117890 | 0.032521 | 0.2759 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.073665 | 0.025731 | 0.3493 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.117678 | 0.027571 | 0.2343 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.076540 | 0.022728 | 0.2969 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.117616 | 0.037660 | 0.3202 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.150618 | 0.050980 | 0.3385 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.153950 | 0.048061 | 0.3122 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.143439 | 0.048535 | 0.3384 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.030366 | 0.031397 | 1.0340 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.070565 | 0.052957 | 0.7505 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 1.822304 | 1.015805 | 0.5574 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 3.191472 | 0.580508 | 0.1819 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 3.822885 | 0.613047 | 0.1604 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.156839 | 0.036772 | 0.2345 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.552623 | 0.257954 | 0.1661 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.732291 | 0.358137 | 0.4891 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.121201 | 0.012755 | 0.1052 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.083125 | 0.025364 | 0.3051 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.081387 | 0.025500 | 0.3133 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.120907 | 0.040793 | 0.3374 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.121403 | 0.012615 | 0.1039 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.070809 | 0.014291 | 0.2018 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.068173 | 0.851414 | 12.4891 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.068082 | 0.852148 | 12.5166 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.071194 | 0.921468 | 12.9431 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.071555 | 0.013838 | 0.1934 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.318052 | 0.283877 | 0.8925 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.321930 | 0.286738 | 0.8907 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006304 | 0.005756 | 0.9131 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | avx2 | avx2 | rotate90_cw:transpose=avx2;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.527585 | 0.532062 | 1.0085 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.310964 | 0.136772 | 0.4398 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.396592 | 0.050842 | 0.1282 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.344865 | 0.288998 | 0.8380 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.043174 | 0.036616 | 0.8481 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.041435 | 0.036287 | 0.8758 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.127090 | 0.111119 | 0.8743 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 1.600633 | 1.400564 | 0.8750 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.128537 | 0.109972 | 0.8556 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.126358 | 0.110769 | 0.8766 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.556841 | 0.455023 | 0.8172 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.070269 | 0.061051 | 0.8688 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.011327 | 0.008810 | 0.7778 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010248 | 0.008910 | 0.8694 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.031496 | 0.027194 | 0.8634 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.214744 | 0.198104 | 0.9225 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.032828 | 0.027275 | 0.8308 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031699 | 0.027313 | 0.8616 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.094481 | 0.081882 | 0.8667 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.757583 | 0.238736 | 0.3151 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000003 | 0.000008 | 3.3600 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.062449 | 0.122533 | 1.9621 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 1080x1920 | 0.436369 | 0.384534 | 0.8812 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 479x641 | 0.064561 | 0.061456 | 0.9519 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 480x640 | 0.056428 | 0.054910 | 0.9731 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 720x1280 | 0.179118 | 0.183189 | 1.0227 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 1080x1920 | 3.708180 | 2.874009 | 0.7750 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 479x641 | 0.138444 | 0.176243 | 1.2730 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.131223 | 0.174664 | 1.3310 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 720x1280 | 0.974466 | 0.609369 | 0.6253 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 1080x1920 | 0.107935 | 0.105411 | 0.9766 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 479x641 | 0.020587 | 0.019383 | 0.9415 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 480x640 | 0.014907 | 0.013568 | 0.9102 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 720x1280 | 0.046010 | 0.044514 | 0.9675 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 0.465403 | 1.045840 | 2.2472 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.073301 | 0.153710 | 2.0970 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.060910 | 0.154226 | 2.5320 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 0.172704 | 0.461482 | 2.6721 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005247 | 0.005187 | 0.9885 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.054259 | 0.019345 | 0.3565 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.066618 | 0.024090 | 0.3616 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.056889 | 0.020257 | 0.3561 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.057312 | 0.021116 | 0.3684 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | box_mean:vertical=rolling_u16;horizontal=opencv_ui;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.131008 | 0.356338 | 2.7200 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | colormap_lut256 | scalar | unknown | colormap_lut256 | CV_8U | 1 | continuous | 480x640 | 0.179662 | 0.330045 | 1.8370 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.339369 | 2.334415 | 0.9979 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.040055 | 0.022419 | 0.5597 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_gray_d5_lut | scalar | unknown | bilateral:disk13;weights=distance_lut | CV_8U | 1 | continuous | 480x640 | 4.338185 | 1.458030 | 0.3361 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | opencv_ui | unknown | blend:u8c3=opencv_ui;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.553973 | 0.857985 | 1.5488 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.005345 | 0.008382 | 1.5681 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | box_mean:vertical=rolling_u16;horizontal=opencv_ui;tail=scalar | CV_8U | 1 | continuous | 1080x1920 | 0.397052 | 0.270141 | 0.6804 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | box_mean:vertical=rolling_u16;horizontal=opencv_ui;tail=scalar | CV_8U | 1 | continuous | 479x641 | 0.062391 | 0.043144 | 0.6915 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | box_mean:vertical=rolling_u16;horizontal=opencv_ui;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.061470 | 0.042796 | 0.6962 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | box_mean:vertical=rolling_u16;horizontal=opencv_ui;tail=scalar | CV_8U | 1 | continuous | 720x1280 | 0.180619 | 0.118919 | 0.6584 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.091400 | 0.126095 | 1.3796 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.271429 | 0.352711 | 1.2995 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.349550 | 0.467827 | 1.3384 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.478633 | 0.120733 | 0.2522 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.507250 | 0.123433 | 0.2433 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.633348 | 0.161420 | 0.2549 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.083602 | 0.068975 | 0.8250 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.049866 | 0.023032 | 0.4619 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 4.755780 | 32.505253 | 6.8349 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.725218 | 4.802758 | 6.6225 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.717549 | 4.787818 | 6.6725 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 2.085969 | 14.344207 | 6.8765 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000793 | 0.000190 | 0.2395 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000789 | 0.000216 | 0.2730 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000780 | 0.000106 | 0.1352 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000807 | 0.000363 | 0.4492 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.115507 | 0.049855 | 0.4316 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.283775 | 0.402112 | 1.4170 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.019393 | 0.016880 | 0.8704 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.200745 | 0.157871 | 0.7864 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.268140 | 0.167701 | 0.6254 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.066975 | 0.048544 | 0.7248 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.017928 | 0.007365 | 0.4108 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.018650 | 0.007392 | 0.3964 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.037040 | 0.022353 | 0.6035 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.045547 | 0.033351 | 0.7322 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.105651 | 0.091666 | 0.8676 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.121306 | 0.107525 | 0.8864 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.034909 | 0.023054 | 0.6604 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.045601 | 0.033362 | 0.7316 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000937 | 0.002642 | 2.8196 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | avx2 | avx2 | cvtcolor_packed:reorder=avx2;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.041556 | 0.028519 | 0.6863 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.144414 | 0.050318 | 0.3484 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.984528 | 0.396298 | 0.4025 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.146096 | 0.065656 | 0.4494 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.145909 | 0.059268 | 0.4062 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.437935 | 0.177188 | 0.4046 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.146085 | 0.065294 | 0.4470 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.978648 | 0.087834 | 0.0898 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | avx2 | avx2 | cvtcolor_packed:reorder=avx2;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.086239 | 0.087567 | 1.0154 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | avx2 | avx2 | cvtcolor_packed:reorder=avx2;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.039699 | 0.024720 | 0.6227 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv444:encode=opencv_ui;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.578957 | 0.125887 | 0.2174 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.849754 | 0.613929 | 0.7225 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.423396 | 0.061032 | 0.1441 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420p:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.078026 | 0.095655 | 1.2259 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.077409 | 0.096164 | 1.2423 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv444:decode=opencv_ui;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.812429 | 0.117640 | 0.1448 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv422packed:decode=avx2;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.140878 | 0.093297 | 0.6623 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.077974 | 0.096234 | 1.2342 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.799114 | 0.116327 | 0.0647 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.329531 | 0.132874 | 0.4032 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.073794 | 0.028800 | 0.3903 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.070797 | 0.027395 | 0.3869 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.164616 | 0.067104 | 0.4076 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.159695 | 0.062527 | 0.3915 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.203690 | 0.079573 | 0.3907 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.182841 | 0.162634 | 0.8895 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.329824 | 0.132530 | 0.4018 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.073880 | 0.028731 | 0.3889 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.070637 | 0.027539 | 0.3899 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.163953 | 0.067326 | 0.4106 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.158639 | 0.059872 | 0.3774 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.202478 | 0.078579 | 0.3881 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.405508 | 0.557916 | 1.3758 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.078679 | 0.087974 | 1.1181 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.078499 | 0.086586 | 1.1030 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.194605 | 0.250317 | 1.2863 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.093142 | 0.074706 | 0.8021 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.296846 | 0.231618 | 0.7803 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.292128 | 0.304790 | 1.0433 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.194276 | 0.249160 | 1.2825 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.195742 | 0.251841 | 1.2866 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.249472 | 0.332743 | 1.3338 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.149954 | 0.069141 | 0.4611 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 1080x1920 | 0.340193 | 0.572857 | 1.6839 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 479x641 | 0.071566 | 0.115193 | 1.6096 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.068915 | 0.107662 | 1.5622 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 720x1280 | 0.164824 | 0.271011 | 1.6442 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.154371 | 0.134683 | 0.8725 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.441164 | 0.399147 | 0.9048 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.553500 | 0.512453 | 0.9258 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.158248 | 0.257545 | 1.6275 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.188455 | 0.339016 | 1.7989 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.210653 | 0.335321 | 1.5918 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000206 | 0.000288 | 1.3952 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000106 | 0.000145 | 1.3722 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.003044 | 0.002942 | 0.9666 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000386 | 0.001221 | 3.1624 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000367 | 0.000802 | 2.1873 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.146520 | 4.836406 | 33.0085 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.025871 | 0.718081 | 27.7563 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.022528 | 0.719163 | 31.9234 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.069293 | 2.149489 | 31.0205 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000076 | 0.000090 | 1.1866 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000008 | 0.000015 | 1.7831 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000143 | 0.000097 | 0.6809 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.505286 | 0.041403 | 0.0819 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000052 | 0.000107 | 2.0674 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000006 | 0.000018 | 2.9500 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.503343 | 0.214987 | 0.4271 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 1.058172 | 0.559103 | 0.5284 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.160883 | 0.082104 | 0.5103 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.164212 | 0.083355 | 0.5076 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.474348 | 0.249847 | 0.5267 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.478491 | 0.249397 | 0.5212 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.624641 | 0.331947 | 0.5314 |  |
| MATCH_TEMPLATE | METHOD_0 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.759957 | 1.869250 | 1.0621 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.936768 | 1.938587 | 1.0009 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.566480 | 1.362966 | 0.8701 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.917746 | 1.786849 | 0.9317 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.920221 | 0.305475 | 0.3320 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.012672 | 0.080474 | 6.3508 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 1.523639 | 1.482313 | 0.9729 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.533284 | 0.303149 | 0.5685 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 7.254346 | 6.735803 | 0.9285 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.993999 | 1.010572 | 1.0167 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 1.299889 | 0.985633 | 0.7582 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 3.393542 | 2.948778 | 0.8689 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 7.626683 | 7.255589 | 0.9513 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 479x641 | 1.076211 | 1.069693 | 0.9939 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 480x640 | 1.307336 | 1.040360 | 0.7958 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 3.525285 | 3.135482 | 0.8894 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.203164 | 0.126035 | 0.6204 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.961934 | 0.384007 | 0.3992 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | avx2 | avx2 | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=avx2;store=avx2;tail=fixed_scalar | CV_8U | 3 | continuous | 480x640 | 0.137848 | 0.271350 | 1.9685 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | avx2 | avx2 | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=avx2;store=avx2;tail=fixed_scalar | CV_8U | 3 | roi | 479x641 | 0.135415 | 0.263098 | 1.9429 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.443904 | 0.229171 | 0.5163 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.066711 | 0.040274 | 0.6037 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.065587 | 0.039033 | 0.5951 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.197094 | 0.105663 | 0.5361 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.209256 | 0.141593 | 0.6767 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.209592 | 0.143333 | 0.6839 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.592345 | 0.072088 | 0.1217 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.626183 | 0.518610 | 0.8282 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.119693 | 0.087764 | 0.7332 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.114698 | 0.085903 | 0.7490 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.298157 | 0.238665 | 0.8005 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.151877 | 0.092632 | 0.6099 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.421143 | 0.267936 | 0.6362 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.534862 | 0.377586 | 0.7059 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.300831 | 0.234687 | 0.7801 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.307776 | 0.239961 | 0.7797 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.391695 | 0.310536 | 0.7928 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.266090 | 0.503113 | 1.8908 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 479x641 | 0.058544 | 0.075670 | 1.2925 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 480x640 | 0.057451 | 0.072506 | 1.2620 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 720x1280 | 0.131056 | 0.216335 | 1.6507 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 3 | continuous | 480x640 | 0.122398 | 0.224324 | 1.8327 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 4 | continuous | 480x640 | 0.155372 | 0.341207 | 2.1961 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.228603 | 0.068654 | 0.3003 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.147495 | 0.207121 | 1.4043 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.293688 | 0.289960 | 0.9873 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.132079 | 0.096056 | 0.7273 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.056745 | 0.069191 | 1.2193 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007875 | 0.009987 | 1.2682 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.007884 | 0.010028 | 1.2719 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.024723 | 0.031623 | 1.2791 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.333255 | 0.494323 | 1.4833 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.816356 | 5.235961 | 2.8827 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.294553 | 0.788230 | 2.6760 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.294840 | 0.771289 | 2.6160 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.828703 | 2.323640 | 2.8039 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.301912 | 0.926591 | 3.0691 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.886523 | 1.271170 | 1.4339 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.167169 | 1.741167 | 1.4918 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.812684 | 1.034172 | 1.2725 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.068146 | 0.964561 | 0.9030 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 1080x1920 | 13.067352 | 12.152009 | 0.9300 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 479x641 | 1.918370 | 1.790653 | 0.9334 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 480x640 | 1.918217 | 1.754064 | 0.9144 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 720x1280 | 5.691469 | 5.311146 | 0.9332 | Projective U8 C3 sampling with exact bilinear table |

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
