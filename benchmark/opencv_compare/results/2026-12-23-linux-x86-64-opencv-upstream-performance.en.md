# cvh vs OpenCV 4.14.0-pre on Intel Xeon Platinum 8573C (Linux x86-64) · 2026-12-23

Generated at (UTC): `2026-12-23 08:09:08Z`

## Scope

- `cvh` is a pure header-only library; every CVH row enters through the public `cvh::headers` API.
- The benchmark uses product `Auto` dispatch with eligible specialized kernels, OpenCV UI and scalar fallbacks.
- Direct architecture-specific dispatch is allowed and recorded. `CVH algorithm`, `CVH dispatch`, `Observed ISA`, and stage-level `Kernel route` remain separate fields; unavailable ISA observation is reported as `unknown` rather than inferred from the host.
- The reference is the upstream OpenCV build recorded in the metadata, running on the same host with matching inputs and parameters.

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
- CPU: `INTEL(R) XEON(R) PLATINUM 8573C`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `b878b853ba47081d1abfd102d9656732e3ee32df`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`
- The [summary CSV](2026-12-23-linux-x86-64-opencv-upstream-performance.csv) uses the median of three OpenCV/cvh ratios per case. Both timings come from the same run, identified by `source_run`. The [metadata](2026-12-23-linux-x86-64-opencv-upstream-performance.meta.json) lists all three timestamps.

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.9452`; median: `0.9873`.
- CVH faster: `160`; OpenCV faster or equal: `209`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.9900 | 0.9965 | 81 | 102 |
| imgproc | 186 | 0.9031 | 0.8965 | 79 | 107 |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.9772 | OpenCV `1.02x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.9682 | OpenCV `1.03x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.9832 | OpenCV `1.02x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9990 | OpenCV `1.00x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 1.0044 | CVH `1.00x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.9864 | OpenCV `1.01x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.8295 | OpenCV `1.21x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.9139 | OpenCV `1.09x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3387 | OpenCV `2.95x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2960 | CVH `1.30x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.8948 | OpenCV `1.12x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 2.8961 | CVH `2.90x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.6542 | OpenCV `1.53x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 0.9959 | OpenCV `1.00x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.7692 | OpenCV `1.30x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.4190 | CVH `2.42x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 7.3921 | CVH `7.39x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 2.6564 | CVH `2.66x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 6.4004 | CVH `6.40x` |
| GEMM | gemm_nn, gemm_nn_packed_b | avx2 | avx2 | 10 | 5.3794 | CVH `5.38x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.2132 | CVH `1.21x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0483 | CVH `1.05x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 1.6045 | CVH `1.60x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.4219 | OpenCV `2.37x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.7477 | OpenCV `1.34x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0205 | CVH `1.02x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0233 | CVH `1.02x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0115 | CVH `1.01x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1212 | OpenCV `8.25x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.6472 | OpenCV `1.55x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.0882 | CVH `1.09x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.9768 | OpenCV `1.02x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.3932 | OpenCV `2.54x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.1154 | OpenCV `8.66x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.0145 | CVH `1.01x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.6071 | OpenCV `1.65x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.6097 | OpenCV `1.64x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 3.8023 | CVH `3.80x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.9970 | OpenCV `1.00x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.4364 | OpenCV `2.29x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.6151 | OpenCV `1.63x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.3805 | CVH `1.38x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.8433 | OpenCV `1.19x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.7111 | OpenCV `1.41x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1700 | OpenCV `5.88x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3599 | OpenCV `2.78x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 0.8299 | OpenCV `1.21x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.2256 | CVH `1.23x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.2096 | CVH `1.21x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 1.0946 | CVH `1.09x` |
| ROTATE | phase1_public_header | avx2 | avx2 | 1 | 2.2165 | CVH `2.22x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 1.0113 | CVH `1.01x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.2539 | OpenCV `3.94x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.9693 | OpenCV `1.03x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.3982 | OpenCV `2.51x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 4.4978 | CVH `4.50x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.8011 | CVH `1.80x` |
| TRANSPOSE | transpose_interleaved_c3, transpose_tiled | avx2, opencv_ui | avx2, unknown | 16 | 1.0606 | CVH `1.06x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0133 | CVH `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4646 | OpenCV `2.15x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.5311 | OpenCV `1.88x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.4714 | OpenCV `2.12x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.4260 | OpenCV `2.35x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.2966 | OpenCV `3.37x` |
| APPLY_COLOR_MAP | colormap_lut256 | scalar | unknown | 1 | 1.9127 | CVH `1.91x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.0967 | CVH `1.10x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.7410 | OpenCV `1.35x` |
| BILATERAL_FILTER | bilateral_gray_d5_lut | scalar | unknown | 1 | 0.2321 | OpenCV `4.31x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.3107 | OpenCV `3.22x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 4.0079 | CVH `4.01x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.4527 | OpenCV `2.21x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 1.2774 | CVH `1.28x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4733 | OpenCV `2.11x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 7.9987 | CVH `8.00x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.6606 | OpenCV `1.51x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4981 | OpenCV `2.01x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 1.0075 | CVH `1.01x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.6917 | CVH `1.69x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.7529 | OpenCV `1.33x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.8188 | OpenCV `1.22x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.8242 | OpenCV `1.21x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 5.6306 | CVH `5.63x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | avx2, opencv_ui, scalar | avx2, unknown | 17 | 0.3687 | OpenCV `2.71x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | avx2 | avx2 | 1 | 0.9305 | OpenCV `1.07x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0669 | OpenCV `14.95x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4500 | OpenCV `2.22x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8889 | OpenCV `1.13x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4494 | OpenCV `2.23x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.5362 | CVH `1.54x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.6872 | OpenCV `1.46x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | avx2, opencv_ui | avx2, unknown | 10 | 1.4533 | CVH `1.45x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.6406 | CVH `1.64x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.6994 | CVH `1.70x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 1.0256 | CVH `1.03x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.1443 | CVH `3.14x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.4538 | CVH `2.45x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 9.0131 | CVH `9.01x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.4895 | CVH `1.49x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 2.2827 | CVH `2.28x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7948 | OpenCV `1.26x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.0723 | OpenCV `13.83x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.3747 | CVH `2.37x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.9715 | CVH `2.97x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.5698 | OpenCV `1.76x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.6400 | OpenCV `1.56x` |
| MATCH_TEMPLATE | correlation_four_columns | avx2 | avx2 | 4 | 1.1681 | CVH `1.17x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.9416 | OpenCV `1.06x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 7.9667 | CVH `7.97x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 1.4387 | CVH `1.44x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.4123 | OpenCV `2.43x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | avx2, scalar | avx2, unknown | 8 | 1.2682 | CVH `1.27x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | opencv_ui, scalar | unknown | 10 | 0.5412 | OpenCV `1.85x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1316 | OpenCV `7.60x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7775 | OpenCV `1.29x` |
| SOBEL | derivative_convolve | avx2 | avx2 | 6 | 1.5613 | CVH `1.56x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.2911 | OpenCV `3.43x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.3751 | CVH `1.38x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 2.0810 | CVH `2.08x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.1563 | CVH `1.16x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.5526 | OpenCV `1.81x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.7648 | CVH `1.76x` |
| WARP_PERSPECTIVE | projective_c3_table | avx2 | avx2 | 4 | 1.0651 | CVH `1.07x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.076986 | 0.075232 | 0.9772 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.855394 | 0.859395 | 1.0047 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.123027 | 0.122152 | 0.9929 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.123057 | 0.121904 | 0.9906 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.380424 | 0.380798 | 1.0010 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 3.089913 | 3.101505 | 1.0038 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.383740 | 0.379233 | 0.9883 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.384129 | 0.381860 | 0.9941 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.157986 | 1.153850 | 0.9964 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.211148 | 0.211705 | 1.0026 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.012301 | 0.008531 | 0.6935 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009066 | 0.008854 | 0.9766 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.075783 | 0.073772 | 0.9735 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.639006 | 0.640753 | 1.0027 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.079521 | 0.076875 | 0.9667 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.081053 | 0.077217 | 0.9527 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.289743 | 0.291188 | 1.0050 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.078016 | 0.076703 | 0.9832 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031906 | 0.031873 | 0.9990 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.074469 | 0.074797 | 1.0044 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.076299 | 0.075258 | 0.9864 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.011547 | 0.009577 | 0.8295 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.007348 | 0.006715 | 0.9139 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.589282 | 0.199616 | 0.3387 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.027596 | 0.035765 | 1.2960 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.163003 | 0.145862 | 0.8948 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.087963 | 0.254746 | 2.8961 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.005125 | 0.003353 | 0.6542 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.862656 | 0.867216 | 1.0053 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.124828 | 0.122627 | 0.9824 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.122279 | 0.122201 | 0.9994 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.381744 | 0.382041 | 1.0008 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.876919 | 2.907535 | 1.0106 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.382835 | 0.380785 | 0.9946 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.390063 | 0.390232 | 1.0004 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.152387 | 1.149914 | 0.9979 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.508171 | 0.509480 | 1.0026 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.077554 | 0.074607 | 0.9620 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.075261 | 0.076864 | 1.0213 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.226409 | 0.225609 | 0.9965 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.538232 | 1.538881 | 1.0004 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.239482 | 0.225556 | 0.9418 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.226567 | 0.231374 | 1.0212 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.684241 | 0.684510 | 1.0004 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.177255 | 0.136337 | 0.7692 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.029947 | 0.072443 | 2.4190 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011415 | 0.212260 | 18.5953 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.699199 | 0.763636 | 1.0922 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010071 | 0.200306 | 19.8892 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.069885 | 0.185644 | 2.6564 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070273 | 0.449772 | 6.4004 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.045055 | 0.239310 | 5.3115 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.373708 | 2.354169 | 6.2995 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.044848 | 0.215195 | 4.7983 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.025386 | 0.122105 | 4.8100 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.820157 | 18.475068 | 6.5511 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.046791 | 0.240026 | 5.1297 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.347099 | 2.313889 | 6.6664 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.044749 | 0.212349 | 4.7454 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.024181 | 0.093889 | 3.8828 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.883573 | 18.357240 | 6.3661 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000026 | 0.000031 | 1.2132 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.009817 | 0.010291 | 1.0483 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.045475 | 0.072963 | 1.6045 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.702073 | 0.296178 | 0.4219 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.279749 | 0.209172 | 0.7477 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.143728 | 0.144110 | 1.0027 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007559 | 0.007565 | 1.0007 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.007572 | 0.007553 | 0.9976 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.037570 | 0.040713 | 1.0836 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.375088 | 0.370056 | 0.9866 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.031363 | 0.032376 | 1.0323 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.030445 | 0.033170 | 1.0895 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.166441 | 0.164469 | 0.9881 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.146554 | 0.144698 | 0.9873 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007404 | 0.007447 | 1.0058 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.007178 | 0.007492 | 1.0437 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.029828 | 0.030121 | 1.0098 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000017 | 0.000002 | 0.1170 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000016 | 0.000002 | 0.1250 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000016 | 0.000002 | 0.1226 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000017 | 0.000002 | 0.1204 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000042 | 0.000028 | 0.6795 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000044 | 0.000027 | 0.6263 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000042 | 0.000027 | 0.6537 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000043 | 0.000027 | 0.6309 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.058377 | 0.065619 | 1.1240 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.008761 | 0.008648 | 0.9872 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.007485 | 0.008812 | 1.1773 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.020615 | 0.022133 | 1.0736 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.078109 | 0.076294 | 0.9768 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.521676 | 0.205148 | 0.3932 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 1.204365 | 0.139042 | 0.1154 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.074144 | 0.075216 | 1.0145 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.050960 | 0.030937 | 0.6071 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.051614 | 0.031471 | 0.6097 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.057333 | 0.217998 | 3.8023 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.863044 | 0.867380 | 1.0050 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.122729 | 0.122617 | 0.9991 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.123141 | 0.121107 | 0.9835 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.381989 | 0.381226 | 0.9980 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.888493 | 2.893788 | 1.0018 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.380832 | 0.379856 | 0.9974 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.383216 | 0.385960 | 1.0072 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.154074 | 1.147682 | 0.9945 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.213234 | 0.213265 | 1.0001 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.025643 | 0.025822 | 1.0070 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.025805 | 0.025426 | 0.9853 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.081090 | 0.082615 | 1.0188 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.637741 | 0.638898 | 1.0018 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.082780 | 0.081532 | 0.9849 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.082861 | 0.081161 | 0.9795 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.288926 | 0.285919 | 0.9896 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.100016 | 0.052442 | 0.5243 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.049712 | 0.012912 | 0.2597 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.103173 | 0.052426 | 0.5081 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.066908 | 0.026819 | 0.4008 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.095800 | 0.055201 | 0.5762 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057429 | 0.024833 | 0.4324 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.127766 | 0.071813 | 0.5621 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.143110 | 0.083275 | 0.5819 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.135498 | 0.082304 | 0.6074 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.130117 | 0.093766 | 0.7206 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.019778 | 0.027305 | 1.3805 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.079605 | 0.067130 | 0.8433 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.627511 | 0.446229 | 0.7111 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 3.730709 | 0.685329 | 0.1837 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 4.490968 | 0.706171 | 0.1572 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.170100 | 0.042158 | 0.2478 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.496228 | 0.325511 | 0.2176 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.490003 | 0.423767 | 0.8648 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.077874 | 0.014358 | 0.1844 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.043055 | 0.018484 | 0.4293 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.045832 | 0.019954 | 0.4354 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.078268 | 0.018445 | 0.2357 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.085924 | 0.015981 | 0.1860 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.056456 | 0.013143 | 0.2328 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.066785 | 0.858999 | 12.8622 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.067077 | 0.857395 | 12.7822 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.073633 | 0.862865 | 11.7185 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.056745 | 0.012975 | 0.2287 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.246091 | 0.301603 | 1.2256 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.242275 | 0.293048 | 1.2096 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.008016 | 0.008775 | 1.0946 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | avx2 | avx2 | rotate90_cw:transpose=avx2;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.168077 | 0.372542 | 2.2165 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.383805 | 0.388135 | 1.0113 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.309873 | 0.078682 | 0.2539 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.854714 | 0.858201 | 1.0041 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.122621 | 0.122597 | 0.9998 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.121856 | 0.120302 | 0.9872 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.382090 | 0.386945 | 1.0127 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 3.089523 | 3.019959 | 0.9775 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.380840 | 0.379721 | 0.9971 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.380224 | 0.381231 | 1.0026 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.148490 | 1.153753 | 1.0046 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.212017 | 0.212580 | 1.0027 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.012409 | 0.008832 | 0.7118 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009051 | 0.008823 | 0.9747 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.078969 | 0.076238 | 0.9654 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.637517 | 0.638416 | 1.0014 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.080358 | 0.077298 | 0.9619 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.077566 | 0.073769 | 0.9510 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.292221 | 0.292710 | 1.0017 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.527301 | 0.209996 | 0.3982 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000002 | 0.000010 | 4.4978 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.071121 | 0.128099 | 1.8011 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 1080x1920 | 1.251880 | 1.226842 | 0.9800 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 479x641 | 0.128370 | 0.111109 | 0.8655 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 480x640 | 0.144288 | 0.137781 | 0.9549 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 720x1280 | 0.530365 | 0.529012 | 0.9974 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 1080x1920 | 5.849474 | 4.029148 | 0.6888 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 479x641 | 0.666729 | 0.407193 | 0.6107 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.457652 | 0.421775 | 0.9216 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 720x1280 | 1.661483 | 1.837545 | 1.1060 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 1080x1920 | 0.313573 | 0.311790 | 0.9943 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 479x641 | 0.024177 | 0.023350 | 0.9658 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 480x640 | 0.023644 | 0.023398 | 0.9896 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 720x1280 | 0.100012 | 0.089238 | 0.8923 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 0.937135 | 1.638440 | 1.7483 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.127416 | 0.176392 | 1.3844 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.103435 | 0.199908 | 1.9327 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 0.382920 | 0.713991 | 1.8646 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.007379 | 0.007477 | 1.0133 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.064288 | 0.029870 | 0.4646 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.074543 | 0.039588 | 0.5311 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.065620 | 0.030931 | 0.4714 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.073277 | 0.031215 | 0.4260 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 1.255993 | 0.372519 | 0.2966 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | colormap_lut256 | scalar | unknown | colormap_lut256 | CV_8U | 1 | continuous | 480x640 | 0.212116 | 0.405711 | 1.9127 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.426182 | 2.660737 | 1.0967 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.031937 | 0.023664 | 0.7410 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_gray_d5_lut | scalar | unknown | bilateral:disk13;weights=distance_lut | CV_8U | 1 | continuous | 480x640 | 3.416046 | 0.792839 | 0.2321 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 3.294101 | 1.023341 | 0.3107 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.003040 | 0.012185 | 4.0079 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 1.396852 | 0.366533 | 0.2624 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.214978 | 0.051807 | 0.2410 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.217721 | 0.053985 | 0.2480 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.616466 | 0.151139 | 0.2452 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.113389 | 0.149229 | 1.3161 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.350530 | 0.712917 | 2.0338 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.491963 | 1.090839 | 2.2173 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.639733 | 0.166812 | 0.2608 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.700547 | 0.154201 | 0.2201 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.834585 | 0.230411 | 0.2761 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.068356 | 0.087320 | 1.2774 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.055327 | 0.026187 | 0.4733 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 4.800877 | 39.778716 | 8.2857 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.734172 | 5.695163 | 7.7573 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.720685 | 5.697611 | 7.9058 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 2.140800 | 17.245215 | 8.0555 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000459 | 0.000265 | 0.5768 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000366 | 0.000306 | 0.8362 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000201 | 0.000150 | 0.7446 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000708 | 0.000375 | 0.5303 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.135008 | 0.067244 | 0.4981 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.337582 | 0.340119 | 1.0075 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.014204 | 0.024028 | 1.6917 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.294216 | 0.221511 | 0.7529 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.268176 | 0.219576 | 0.8188 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.150229 | 0.140111 | 0.9326 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.015813 | 0.010241 | 0.6477 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.015394 | 0.009593 | 0.6231 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.038943 | 0.033439 | 0.8587 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.078675 | 0.064402 | 0.8186 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.264907 | 0.259474 | 0.9795 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.355467 | 0.347265 | 0.9769 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.039804 | 0.033874 | 0.8510 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.081351 | 0.066302 | 0.8150 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000745 | 0.004196 | 5.6306 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.383227 | 0.047586 | 0.1242 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.226443 | 0.166442 | 0.7350 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.450853 | 0.595780 | 0.4106 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.214636 | 0.094963 | 0.4424 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.220802 | 0.089161 | 0.4038 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.647907 | 0.265465 | 0.4097 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.217852 | 0.096000 | 0.4407 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.831195 | 0.125664 | 0.1512 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.268613 | 0.257063 | 0.9570 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.224790 | 0.036397 | 0.1619 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 2.846662 | 0.170172 | 0.0598 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.794390 | 0.718193 | 0.9041 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.399420 | 0.088957 | 0.2227 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420p:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.111589 | 0.107980 | 0.9677 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.109284 | 0.102268 | 0.9358 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv444:decode=opencv_ui;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.711601 | 0.171715 | 0.2413 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv422packed:decode=avx2;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.203608 | 0.117358 | 0.5764 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.109889 | 0.102248 | 0.9305 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 2.157015 | 0.144310 | 0.0669 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.441212 | 0.211382 | 0.4791 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.076183 | 0.038443 | 0.5046 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.073378 | 0.030898 | 0.4211 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.190381 | 0.081478 | 0.4280 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.176591 | 0.076204 | 0.4315 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.244258 | 0.107923 | 0.4418 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.202366 | 0.179880 | 0.8889 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.439847 | 0.211174 | 0.4801 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.075042 | 0.038720 | 0.5160 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.071379 | 0.029502 | 0.4133 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.192089 | 0.080341 | 0.4182 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.176312 | 0.076167 | 0.4320 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.243183 | 0.108252 | 0.4451 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.489743 | 0.987335 | 2.0160 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.089448 | 0.151058 | 1.6888 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.088830 | 0.149720 | 1.6855 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.228391 | 0.434933 | 1.9043 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.112704 | 0.089882 | 0.7975 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.317107 | 0.351391 | 1.1081 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.404651 | 0.447836 | 1.1067 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.237033 | 0.437960 | 1.8477 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.231505 | 0.436020 | 1.8834 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.300822 | 0.592177 | 1.9685 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.129893 | 0.089259 | 0.6872 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 1080x1920 | 0.476191 | 0.889953 | 1.8689 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 479x641 | 0.088413 | 0.136102 | 1.5394 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.083248 | 0.134237 | 1.6125 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 720x1280 | 0.215960 | 0.368274 | 1.7053 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.176228 | 0.162931 | 0.9245 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.526754 | 0.535049 | 1.0157 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.675952 | 0.733489 | 1.0851 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.210544 | 0.352733 | 1.6753 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.265702 | 0.454322 | 1.7099 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.273966 | 0.498638 | 1.8201 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000215 | 0.000352 | 1.6406 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000110 | 0.000188 | 1.6994 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.002893 | 0.002967 | 1.0256 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000435 | 0.001367 | 3.1443 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000398 | 0.000977 | 2.4538 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.435557 | 2.787654 | 6.4002 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.032215 | 0.403938 | 12.5388 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.032202 | 0.410188 | 12.7382 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.194302 | 1.254314 | 6.4555 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000076 | 0.000113 | 1.4895 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000006 | 0.000014 | 2.2827 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000156 | 0.000124 | 0.7948 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.588012 | 0.042522 | 0.0723 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000053 | 0.000125 | 2.3747 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000007 | 0.000022 | 2.9715 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.611859 | 0.348614 | 0.5698 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 1.053296 | 0.678230 | 0.6439 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.158001 | 0.102321 | 0.6476 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.160900 | 0.100432 | 0.6242 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.471306 | 0.300468 | 0.6375 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.484367 | 0.310710 | 0.6415 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.626497 | 0.404573 | 0.6458 |  |
| MATCH_TEMPLATE | METHOD_0 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.891609 | 2.189929 | 1.1577 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.987845 | 2.264911 | 1.1394 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.657174 | 1.931619 | 1.1656 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.928595 | 2.335151 | 1.2108 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.533235 | 0.502081 | 0.9416 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010660 | 0.084923 | 7.9667 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.282397 | 0.406282 | 1.4387 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.753597 | 0.310696 | 0.4123 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 5.585043 | 7.773985 | 1.3919 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.725862 | 1.146535 | 1.5795 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 1.108008 | 1.102519 | 0.9950 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 2.685478 | 3.387145 | 1.2613 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 6.153901 | 8.271242 | 1.3441 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.842975 | 1.190853 | 1.4127 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 480x640 | 1.154434 | 1.181742 | 1.0237 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 2.959455 | 3.691462 | 1.2473 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.238402 | 0.144957 | 0.6080 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.861274 | 0.430110 | 0.4994 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 1.027969 | 0.323473 | 0.3147 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 1.156499 | 0.327360 | 0.2831 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.599201 | 0.385189 | 0.6428 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.084290 | 0.052027 | 0.6172 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.083905 | 0.054089 | 0.6446 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.269277 | 0.190560 | 0.7077 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.205110 | 0.134905 | 0.6577 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.211049 | 0.141243 | 0.6692 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.704349 | 0.092720 | 0.1316 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.840013 | 0.728193 | 0.8669 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.128806 | 0.113674 | 0.8825 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.127758 | 0.107002 | 0.8375 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.366287 | 0.311792 | 0.8512 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.204524 | 0.115044 | 0.5625 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.675870 | 0.408482 | 0.6044 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.885828 | 0.543695 | 0.6138 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.379491 | 0.334024 | 0.8802 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.372810 | 0.323361 | 0.8674 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.498919 | 0.463544 | 0.9291 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.436173 | 0.807005 | 1.8502 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 479x641 | 0.082162 | 0.101838 | 1.2395 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 480x640 | 0.078098 | 0.090200 | 1.1550 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 1 | continuous | 720x1280 | 0.206292 | 0.328039 | 1.5902 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 3 | continuous | 480x640 | 0.200011 | 0.361379 | 1.8068 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | avx2 | avx2 | sobel3_u8:border=scalar;interior=avx2;store=f32;tail=avx2_overlap | CV_8U | 4 | continuous | 480x640 | 0.259683 | 0.494364 | 1.9037 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.297387 | 0.086583 | 0.2911 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | squared_box_generic | CV_8U | 1 | continuous | 480x640 | 0.236193 | 0.324798 | 1.3751 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.194806 | 0.405386 | 2.0810 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.264902 | 0.253970 | 0.9587 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.142057 | 0.141487 | 0.9960 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007690 | 0.010419 | 1.3548 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.007841 | 0.010616 | 1.3539 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.030687 | 0.036218 | 1.1802 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.108409 | 0.612531 | 0.5526 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.107829 | 5.503697 | 4.9680 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.193703 | 0.847302 | 4.3742 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.192175 | 0.816061 | 4.2464 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.532094 | 2.494245 | 4.6876 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 2.712025 | 1.108462 | 0.4087 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.198607 | 1.516884 | 0.4742 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 3.570306 | 2.204798 | 0.6175 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.568308 | 1.175304 | 2.0681 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.660664 | 1.024344 | 1.5505 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 1080x1920 | 12.909837 | 13.560908 | 1.0504 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 479x641 | 1.889222 | 2.042906 | 1.0813 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 480x640 | 1.863857 | 1.977037 | 1.0607 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 720x1280 | 5.579347 | 5.958704 | 1.0680 | Projective U8 C3 sampling with exact bilinear table |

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
