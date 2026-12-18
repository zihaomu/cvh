# cvh vs OpenCV Benchmark Report (full)

Generated at (UTC): `2026-12-18 07:57:18Z`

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
- Host: `Darwin arm64`
- CPU: `Apple M5`
- Compiler: `Apple clang version 21.0.0 (clang-2100.0.123.102)`
- Build type: `Release`
- CVH commit: `aca6f6624a9b8d27f58e367f6657359702945b96`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `scalar.csv`; metadata: `scalar.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.3305`; median: `0.5018`.
- CVH faster: `79`; OpenCV faster or equal: `290`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.2770 | 0.5015 | 40 | 143 |
| imgproc | 186 | 0.3933 | 0.5065 | 39 | 147 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~145.26x` | OpenCV WITH_LAPACK=ON. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~2.29x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~3.70x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~8.88x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.21x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~23.10x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~1.50x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | OpenCV `~1.03x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.59x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | scalar | unknown | 1 | 0.0453 | OpenCV `22.05x` |
| ADD | scalar | scalar | unknown | 16 | 0.7101 | OpenCV `1.41x` |
| BITWISE_AND | phase1_public_header | scalar | unknown | 1 | 0.0774 | OpenCV `12.91x` |
| BITWISE_NOT | phase1_public_header | scalar | unknown | 1 | 0.0509 | OpenCV `19.66x` |
| BITWISE_OR | phase1_public_header | scalar | unknown | 1 | 0.0778 | OpenCV `12.86x` |
| BITWISE_XOR | phase1_public_header | scalar | unknown | 1 | 0.0773 | OpenCV `12.93x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.9738 | OpenCV `1.03x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7672 | OpenCV `1.30x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.4910 | OpenCV `2.04x` |
| CONVERT_FP16 | phase1_public_header | scalar | unknown | 1 | 0.2507 | OpenCV `3.99x` |
| CONVERT_SCALE_ABS | phase1_public_header | scalar | unknown | 1 | 0.1387 | OpenCV `7.21x` |
| COPY_TO | phase1_public_header | scalar | unknown | 1 | 0.0503 | OpenCV `19.87x` |
| COUNT_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 0.0340 | OpenCV `29.40x` |
| DIVIDE | scalar | scalar | unknown | 16 | 0.7857 | OpenCV `1.27x` |
| EXP | phase1_public_header | scalar | unknown | 1 | 0.2346 | OpenCV `4.26x` |
| EXTRACT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0710 | OpenCV `14.08x` |
| FIND_NON_ZERO | phase1_public_header | scalar | unknown | 3 | 0.1234 | OpenCV `8.10x` |
| FLIP | phase1_public_header | scalar | unknown | 1 | 0.0385 | OpenCV `26.00x` |
| FLIP_ND | phase1_public_header | scalar | unknown | 1 | 0.2913 | OpenCV `3.43x` |
| GEMM | gemm_nn, gemm_nn_packed_b | scalar | unknown | 10 | 0.0069 | OpenCV `145.26x` |
| HAS_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.7508 | CVH `1.75x` |
| INSERT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0667 | OpenCV `14.99x` |
| IN_RANGE | phase1_public_header | scalar | unknown | 1 | 0.0772 | OpenCV `12.96x` |
| LOG | phase1_public_header | scalar | unknown | 1 | 0.2836 | OpenCV `3.53x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9804 | OpenCV `1.02x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0455 | CVH `1.05x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9896 | OpenCV `1.01x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1441 | OpenCV `6.94x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.5443 | OpenCV `1.84x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9869 | OpenCV `1.01x` |
| MAX | phase1_public_header | scalar | unknown | 1 | 1.0170 | CVH `1.02x` |
| MEAN | phase1_public_header | scalar | unknown | 1 | 0.2188 | OpenCV `4.57x` |
| MEAN_STD_DEV | phase1_public_header | scalar | unknown | 1 | 0.1087 | OpenCV `9.20x` |
| MIN | phase1_public_header | scalar | unknown | 1 | 1.0191 | CVH `1.02x` |
| MIN_MAX_IDX | phase1_public_header | scalar | unknown | 1 | 0.0557 | OpenCV `17.96x` |
| MIN_MAX_LOC | phase1_public_header | scalar | unknown | 1 | 0.0637 | OpenCV `15.69x` |
| MIX_CHANNELS | phase1_public_header | scalar | unknown | 1 | 0.0684 | OpenCV `14.63x` |
| MULTIPLY | scalar | scalar | unknown | 16 | 0.7106 | OpenCV `1.41x` |
| NORM | phase1_public_header | scalar | unknown | 6 | 0.0442 | OpenCV `22.61x` |
| NORMALIZE | phase1_public_header | scalar | unknown | 4 | 0.0446 | OpenCV `22.42x` |
| PATCH_NANS | phase1_public_header | scalar | unknown | 1 | 0.4492 | OpenCV `2.23x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9988 | OpenCV `1.00x` |
| POW | phase1_public_header | scalar | unknown | 1 | 0.2278 | OpenCV `4.39x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.3908 | OpenCV `2.56x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.5009 | OpenCV `2.00x` |
| REDUCE | phase1_public_header | scalar | unknown | 10 | 0.0390 | OpenCV `25.66x` |
| REDUCE_ARG_MAX | phase1_public_header | scalar | unknown | 1 | 0.1725 | OpenCV `5.80x` |
| REDUCE_ARG_MIN | phase1_public_header | scalar | unknown | 1 | 0.1505 | OpenCV `6.64x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9773 | OpenCV `1.02x` |
| ROTATE | phase1_public_header | scalar | unknown | 1 | 0.1511 | OpenCV `6.62x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.8255 | OpenCV `1.21x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9593 | OpenCV `1.04x` |
| SUBTRACT | scalar | scalar | unknown | 16 | 0.7085 | OpenCV `1.41x` |
| SUM | phase1_public_header | scalar | unknown | 1 | 0.2168 | OpenCV `4.61x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 3.0422 | CVH `3.04x` |
| TRANSPOSE | scalar | scalar | unknown | 16 | 0.2651 | OpenCV `3.77x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 0.9518 | OpenCV `1.05x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0626 | OpenCV `15.97x` |
| ACCUMULATE_PRODUCT | phase1_public_header | public_header_baseline | unknown | 1 | 0.0558 | OpenCV `17.93x` |
| ACCUMULATE_SQUARE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0694 | OpenCV `14.40x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | public_header_baseline | unknown | 1 | 0.0705 | OpenCV `14.18x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | scalar | unknown | 1 | 0.4926 | OpenCV `2.03x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.3388 | OpenCV `2.95x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.6613 | OpenCV `1.51x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8938 | OpenCV `1.12x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.5049 | OpenCV `1.98x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.4077 | OpenCV `2.45x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.5162 | CVH `2.52x` |
| BOX_FILTER | box3x3 | scalar | unknown | 10 | 0.5394 | OpenCV `1.85x` |
| BUILD_PYRAMID | phase1_public_header | scalar | unknown | 1 | 0.0678 | OpenCV `14.76x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.6457 | OpenCV `1.55x` |
| CANNY | canny_ring_nms | scalar | unknown | 4 | 0.9613 | OpenCV `1.04x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8525 | OpenCV `1.17x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4976 | OpenCV `2.01x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7533 | OpenCV `1.33x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9752 | OpenCV `1.03x` |
| CONVERT_MAPS | phase1_public_header | public_header_baseline | unknown | 1 | 0.0051 | OpenCV `196.77x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.5118 | OpenCV `1.95x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9546 | OpenCV `1.05x` |
| CREATE_HANNING_WINDOW | phase1_public_header | scalar | unknown | 1 | 2.6374 | CVH `2.64x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | scalar | unknown | 17 | 0.2865 | OpenCV `3.49x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | scalar | unknown | 1 | 0.1970 | OpenCV `5.08x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0889 | OpenCV `11.25x` |
| DILATE | morph_rect3x3 | scalar | unknown | 6 | 0.0277 | OpenCV `36.15x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.6723 | OpenCV `1.49x` |
| ERODE | morph_rect3x3 | scalar | unknown | 6 | 0.0274 | OpenCV `36.56x` |
| FILTER2D | cross3_direct | scalar | unknown | 10 | 0.4508 | OpenCV `2.22x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7401 | OpenCV `1.35x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | scalar | unknown | 10 | 0.8207 | OpenCV `1.22x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0574 | CVH `2.06x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.7161 | OpenCV `1.40x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9786 | OpenCV `1.02x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 4.3170 | CVH `4.32x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.4963 | CVH `2.50x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.3762 | CVH `11.38x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.8889 | OpenCV `1.12x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.1990 | CVH `1.20x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7166 | OpenCV `1.40x` |
| INTEGRAL | phase1_public_header | public_header_baseline | unknown | 1 | 0.4097 | OpenCV `2.44x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.7754 | CVH `1.78x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 3.7425 | CVH `3.74x` |
| LAPLACIAN | derivative3_direct | scalar | unknown | 1 | 0.0124 | OpenCV `80.54x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.2411 | OpenCV `4.15x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.0738 | OpenCV `13.54x` |
| MEDIAN_BLUR | median_u8_c1_histogram | scalar | unknown | 1 | 0.0297 | OpenCV `33.62x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.9937 | OpenCV `1.01x` |
| PYR_DOWN | phase1_public_header | scalar | unknown | 1 | 0.1046 | OpenCV `9.56x` |
| PYR_UP | phase1_public_header | scalar | unknown | 1 | 0.2016 | OpenCV `4.96x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 1.6674 | CVH `1.67x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | scalar | unknown | 10 | 0.1476 | OpenCV `6.78x` |
| SCHARR | derivative3_direct | scalar | unknown | 1 | 0.0124 | OpenCV `80.50x` |
| SEP_FILTER2D | binomial3_typed | scalar | unknown | 10 | 0.4536 | OpenCV `2.20x` |
| SOBEL | derivative_convolve | scalar | unknown | 6 | 0.4512 | OpenCV `2.22x` |
| SPATIAL_GRADIENT | spatial_gradient3 | scalar | unknown | 1 | 0.0640 | OpenCV `15.64x` |
| SQR_BOX_FILTER | phase1_public_header | scalar | unknown | 1 | 2.1629 | CVH `2.16x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.3185 | CVH `1.32x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.0268 | OpenCV `37.31x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 1.0246 | CVH `1.02x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.8329 | CVH `1.83x` |
| WARP_PERSPECTIVE | projective_c3_table | scalar | unknown | 4 | 0.9784 | OpenCV `1.02x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.523900 | 0.023758 | 0.0453 | phase1_representative_case |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.223871 | 0.224138 | 1.0012 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.036208 | 0.036571 | 1.0100 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.029862 | 0.029750 | 0.9962 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.094650 | 0.096375 | 1.0182 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.741029 | 0.744633 | 1.0049 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.108979 | 0.109058 | 1.0007 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.088313 | 0.090008 | 1.0192 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.271512 | 0.272029 | 1.0019 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.101633 | 0.051571 | 0.5074 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.019233 | 0.009271 | 0.4820 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.014704 | 0.007158 | 0.4868 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.046958 | 0.023779 | 0.5064 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.318054 | 0.163071 | 0.5127 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.057912 | 0.028929 | 0.4995 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.043525 | 0.022062 | 0.5069 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.135821 | 0.068792 | 0.5065 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.308113 | 0.023863 | 0.0774 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.308058 | 0.015667 | 0.0509 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.308513 | 0.023996 | 0.0778 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.308508 | 0.023863 | 0.0773 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.005814 | 0.005662 | 0.9738 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004063 | 0.003117 | 0.7672 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.157821 | 0.077488 | 0.4910 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.076554 | 0.019192 | 0.2507 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.467296 | 0.064812 | 0.1387 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.458046 | 0.023054 | 0.0503 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.270150 | 0.009187 | 0.0340 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.224346 | 0.241721 | 1.0774 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.036321 | 0.036379 | 1.0016 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.029846 | 0.029613 | 0.9922 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.089604 | 0.092529 | 1.0326 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.787150 | 0.809567 | 1.0285 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.109454 | 0.110392 | 1.0086 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.088962 | 0.090596 | 1.0184 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.274208 | 0.277217 | 1.0110 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.791871 | 0.485033 | 0.6125 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.143758 | 0.087525 | 0.6088 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.111333 | 0.066717 | 0.5993 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.359346 | 0.215587 | 0.5999 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.541117 | 1.511767 | 0.5949 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.437108 | 0.263117 | 0.6019 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.333467 | 0.200342 | 0.6008 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.053383 | 0.652608 | 0.6195 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.346250 | 0.081217 | 0.2346 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.664383 | 0.047188 | 0.0710 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.556908 | 0.040521 | 0.0728 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.574362 | 0.202904 | 0.3533 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.557242 | 0.040763 | 0.0732 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.462004 | 0.017771 | 0.0385 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.472550 | 0.137658 | 0.2913 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.216804 | 0.004229 | 0.0035 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 11.069662 | 0.024037 | 0.0022 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 0.649271 | 0.005700 | 0.0088 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.838646 | 0.133296 | 0.1589 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 96.392000 | 0.171292 | 0.0018 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.222533 | 0.003983 | 0.0033 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 12.434254 | 0.022325 | 0.0018 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 0.636467 | 0.005629 | 0.0088 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.837054 | 0.133754 | 0.1598 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 109.710334 | 0.169584 | 0.0015 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000008 | 1.0000 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003779 | 0.006617 | 1.7508 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.717946 | 0.047904 | 0.0667 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | scalar | unknown | inrange:bounds=scalar;load=scalar;channel_reduce=scalar | CV_8U | 3 | continuous | 480x640 | 1.509733 | 0.116483 | 0.0772 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.477621 | 0.135446 | 0.2836 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.027121 | 0.024663 | 0.9094 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003812 | 0.003679 | 0.9650 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003612 | 0.003617 | 1.0012 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010242 | 0.010771 | 1.0517 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.077879 | 0.079642 | 1.0226 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.012387 | 0.013329 | 1.0760 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.011304 | 0.011950 | 1.0571 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.033858 | 0.034783 | 1.0273 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.025450 | 0.024137 | 0.9484 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003450 | 0.003396 | 0.9843 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003363 | 0.003400 | 1.0112 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010008 | 0.010167 | 1.0158 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000008 | 0.000001 | 0.1496 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000008 | 0.000001 | 0.1466 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000001 | 0.1383 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000008 | 0.000001 | 0.1423 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000027 | 0.000015 | 0.5519 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000028 | 0.000015 | 0.5439 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000029 | 0.000015 | 0.5354 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000028 | 0.000015 | 0.5461 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.025725 | 0.024271 | 0.9435 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004250 | 0.003854 | 0.9069 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003925 | 0.004354 | 1.1093 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011304 | 0.011296 | 0.9993 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.023775 | 0.024179 | 1.0170 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.921283 | 0.201579 | 0.2188 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | scalar | unknown | mean_stddev:load=scalar;accumulate=welford_long_double | CV_32F | 3 | continuous | 480x640 | 1.264917 | 0.137538 | 0.1087 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.023567 | 0.024017 | 1.0191 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.615962 | 0.034296 | 0.0557 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.539158 | 0.034358 | 0.0637 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.099271 | 0.143504 | 0.0684 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.223042 | 0.232463 | 1.0422 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.036525 | 0.036338 | 0.9949 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.029425 | 0.030029 | 1.0205 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.089604 | 0.092871 | 1.0365 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.753033 | 0.744787 | 0.9890 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.109183 | 0.109383 | 1.0018 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.087975 | 0.090717 | 1.0312 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.273275 | 0.273571 | 1.0011 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.101829 | 0.051617 | 0.5069 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.019221 | 0.009233 | 0.4804 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.014517 | 0.007162 | 0.4934 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.046917 | 0.023742 | 0.5060 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.329667 | 0.158421 | 0.4805 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.057717 | 0.028946 | 0.5015 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.043525 | 0.022012 | 0.5057 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.132504 | 0.067300 | 0.5079 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.615533 | 0.020700 | 0.0336 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.538467 | 0.010604 | 0.0197 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.683996 | 0.027567 | 0.0403 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.539088 | 0.023900 | 0.0443 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.538829 | 0.036612 | 0.0679 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.388263 | 0.036150 | 0.0931 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 0.969992 | 0.031354 | 0.0323 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 1.005825 | 0.045012 | 0.0448 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 1.083892 | 0.057308 | 0.0529 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 1.156075 | 0.059788 | 0.0517 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.042596 | 0.019133 | 0.4492 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.034200 | 0.034158 | 0.9988 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.400067 | 0.318996 | 0.2278 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.171104 | 0.469592 | 0.4010 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 1.237337 | 0.471208 | 0.3808 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.128621 | 0.029758 | 0.2314 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.357775 | 0.259221 | 0.7245 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.358404 | 0.268642 | 0.7496 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.693404 | 0.014888 | 0.0215 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.992825 | 0.018433 | 0.0186 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.992900 | 0.018392 | 0.0185 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.699654 | 0.018433 | 0.0263 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.746063 | 0.015017 | 0.0201 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.693504 | 0.010721 | 0.0155 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.994542 | 0.158929 | 0.1598 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.994138 | 0.158471 | 0.1594 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.693387 | 0.260408 | 0.3756 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.769463 | 0.010750 | 0.0140 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.889725 | 0.153517 | 0.1725 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.920604 | 0.138542 | 0.1505 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004946 | 0.004833 | 0.9773 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | scalar | unknown | rotate90_cw:transpose=scalar;flip=scalar;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.707783 | 0.106946 | 0.1511 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.115783 | 0.095579 | 0.8255 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.039950 | 0.038325 | 0.9593 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.222542 | 0.224158 | 1.0073 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.036237 | 0.036529 | 1.0080 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.029421 | 0.029683 | 1.0089 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.091621 | 0.093483 | 1.0203 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.757679 | 0.746687 | 0.9855 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.109079 | 0.109092 | 1.0001 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.087917 | 0.089371 | 1.0165 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.269279 | 0.271954 | 1.0099 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.101621 | 0.051621 | 0.5080 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.019258 | 0.009258 | 0.4807 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.014513 | 0.007150 | 0.4927 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.046875 | 0.023750 | 0.5067 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.330667 | 0.165938 | 0.5018 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.057929 | 0.029054 | 0.5015 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.045012 | 0.022367 | 0.4969 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.133837 | 0.066883 | 0.4997 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.929225 | 0.201421 | 0.2168 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0000 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.014513 | 0.044150 | 3.0422 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 1.642708 | 0.706333 | 0.4300 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.232217 | 0.038717 | 0.1667 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.188163 | 0.071075 | 0.3777 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.610567 | 0.302283 | 0.4951 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.629258 | 1.871525 | 0.7118 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.343662 | 0.142621 | 0.4150 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.267417 | 0.162087 | 0.6061 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.871696 | 0.598450 | 0.6865 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.302196 | 0.126812 | 0.0974 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.229333 | 0.012450 | 0.0543 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.174608 | 0.007037 | 0.0403 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.572542 | 0.028671 | 0.0501 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.720521 | 0.781521 | 0.4542 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.273333 | 0.101471 | 0.3712 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.225408 | 0.083517 | 0.3705 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.726729 | 0.393662 | 0.5417 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003892 | 0.003704 | 0.9518 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.312967 | 0.019600 | 0.0626 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.386292 | 0.021542 | 0.0558 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.279308 | 0.019396 | 0.0694 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.309633 | 0.021833 | 0.0705 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.449392 | 0.221354 | 0.4926 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.703896 | 0.238471 | 0.3388 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.954877 | 1.292830 | 0.6613 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010822 | 0.009673 | 0.8938 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.836104 | 0.927033 | 0.5049 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 0.541137 | 0.220604 | 0.4077 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001673 | 0.004208 | 2.5162 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.882042 | 0.284979 | 0.3231 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.141187 | 0.046238 | 0.3275 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.134129 | 0.043913 | 0.3274 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.396846 | 0.123471 | 0.3111 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.057937 | 0.105350 | 1.8183 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.165296 | 0.299167 | 1.8099 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.205692 | 0.398838 | 1.9390 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.411758 | 0.127508 | 0.3097 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.383308 | 0.122438 | 0.3194 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.552238 | 0.169275 | 0.3065 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.303867 | 0.020592 | 0.0678 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.033421 | 0.021579 | 0.6457 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 30.449958 | 29.409825 | 0.9658 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 4.562583 | 4.371583 | 0.9581 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 4.291575 | 4.162187 | 0.9699 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 13.739562 | 13.072637 | 0.9515 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000200 | 0.000204 | 1.0188 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000217 | 0.000173 | 0.8000 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000118 | 0.000086 | 0.7289 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000188 | 0.000167 | 0.8891 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.065308 | 0.032496 | 0.4976 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.188138 | 0.141725 | 0.7533 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010810 | 0.010542 | 0.9752 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 2 | continuous | 480x640 | 12.743217 | 0.064767 | 0.0051 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.121611 | 0.062240 | 0.5118 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.044000 | 0.043246 | 0.9829 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.007592 | 0.006925 | 0.9122 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.007267 | 0.006717 | 0.9243 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.020150 | 0.019500 | 0.9677 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.028387 | 0.026388 | 0.9295 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.077296 | 0.082375 | 1.0657 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.108892 | 0.102475 | 0.9411 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.021400 | 0.020400 | 0.9533 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.028596 | 0.026412 | 0.9236 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.000471 | 0.001242 | 2.6374 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.274617 | 0.020008 | 0.0729 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.088904 | 0.043417 | 0.4884 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.259667 | 0.219125 | 0.8439 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.039950 | 0.033750 | 0.8448 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.038425 | 0.032517 | 0.8462 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.115283 | 0.097596 | 0.8466 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.038529 | 0.032521 | 0.8441 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.384421 | 0.058700 | 0.1527 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.152012 | 0.065600 | 0.4315 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.129746 | 0.016721 | 0.1289 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.308442 | 0.077708 | 0.2519 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.362871 | 0.063275 | 0.1744 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.182575 | 0.039833 | 0.2182 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.918142 | 0.072992 | 0.0795 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.405875 | 0.073337 | 0.1807 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.308787 | 0.058800 | 0.1904 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.416371 | 0.071908 | 0.1727 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | scalar | unknown | yuv420sp:two_plane=scalar | CV_8U | 1 | continuous | 480x640 | 0.358846 | 0.070683 | 0.1970 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.486342 | 0.043242 | 0.0889 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 5.751792 | 0.147979 | 0.0257 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.872954 | 0.023604 | 0.0270 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.842517 | 0.022583 | 0.0268 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 2.534083 | 0.066133 | 0.0261 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.241079 | 0.067379 | 0.0301 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.938217 | 0.089983 | 0.0306 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.137071 | 0.092146 | 0.6723 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 5.719000 | 0.142054 | 0.0248 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.873379 | 0.023033 | 0.0264 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.828000 | 0.022371 | 0.0270 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 2.526617 | 0.066037 | 0.0261 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.247908 | 0.066996 | 0.0298 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.941983 | 0.089325 | 0.0304 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.374958 | 0.607283 | 0.4417 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.215258 | 0.095325 | 0.4428 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.207696 | 0.091104 | 0.4386 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.615533 | 0.265071 | 0.4306 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.134704 | 0.070792 | 0.5255 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.397204 | 0.190129 | 0.4787 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.517667 | 0.241150 | 0.4658 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.638183 | 0.274062 | 0.4294 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.612429 | 0.264912 | 0.4326 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.846425 | 0.364800 | 0.4310 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.091600 | 0.067792 | 0.7401 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.297588 | 0.211137 | 0.7095 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.062575 | 0.032096 | 0.5129 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.058550 | 0.030388 | 0.5190 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.138354 | 0.090933 | 0.6573 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.105575 | 0.114533 | 1.0849 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.272458 | 0.320379 | 1.1759 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.352700 | 0.424858 | 1.2046 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.158692 | 0.099075 | 0.6243 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.175687 | 0.315388 | 1.7952 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.203429 | 0.131883 | 0.6483 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000130 | 0.000268 | 2.0574 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000129 | 0.000092 | 0.7161 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.001030 | 0.001008 | 0.9786 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000239 | 0.001032 | 4.3170 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000279 | 0.000696 | 2.4963 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.090429 | 1.084242 | 11.9900 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.019037 | 0.160675 | 8.4399 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.011625 | 0.154592 | 13.2982 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.037288 | 0.464088 | 12.4462 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000075 | 0.000067 | 0.8889 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000004 | 0.000005 | 1.1990 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000100 | 0.000072 | 0.7166 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.108838 | 0.044588 | 0.4097 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000037 | 0.000066 | 1.7754 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000003 | 0.000013 | 3.7425 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 9.908658 | 0.123029 | 0.0124 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.773021 | 0.186037 | 0.2407 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.118683 | 0.028583 | 0.2408 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.110796 | 0.027567 | 0.2488 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.346438 | 0.082513 | 0.2382 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.355729 | 0.085596 | 0.2406 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.480908 | 0.114221 | 0.2375 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 14.911263 | 1.183979 | 0.0794 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 13.030633 | 1.063304 | 0.0816 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.578762 | 0.766996 | 0.0610 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.819879 | 0.964713 | 0.0753 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median_u8_c1_histogram | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 8.769717 | 0.260883 | 0.0297 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.048013 | 0.047711 | 0.9937 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.600762 | 0.062817 | 0.1046 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.800808 | 0.161433 | 0.2016 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.580079 | 6.380662 | 2.4730 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.334271 | 0.767912 | 2.2973 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.479196 | 0.738658 | 1.5415 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.237221 | 4.660113 | 3.7666 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 4.503400 | 5.557342 | 1.2340 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.620475 | 0.783921 | 1.2634 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.758746 | 0.755687 | 0.9960 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.033133 | 2.371908 | 1.1666 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.102300 | 0.089225 | 0.8722 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.292087 | 0.266737 | 0.9132 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;interpolate=fixed8_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.537833 | 0.062321 | 0.1159 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;interpolate=fixed8_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.520933 | 0.059554 | 0.1143 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 2.971571 | 0.087600 | 0.0295 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.430629 | 0.013458 | 0.0313 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.486229 | 0.013017 | 0.0268 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.317021 | 0.040363 | 0.0306 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.132946 | 0.103554 | 0.7789 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.132617 | 0.104500 | 0.7880 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 9.506533 | 0.118092 | 0.0124 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.917754 | 0.644613 | 0.3361 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.287425 | 0.094363 | 0.3283 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.279758 | 0.090846 | 0.3247 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.850446 | 0.262833 | 0.3091 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.068542 | 0.081300 | 1.1861 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.304154 | 0.215913 | 0.7099 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.233996 | 0.278167 | 1.1888 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.856888 | 0.272667 | 0.3182 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.810300 | 0.273071 | 0.3370 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.175737 | 0.364804 | 0.3103 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.819946 | 0.858788 | 0.4719 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.262400 | 0.119058 | 0.4537 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.263200 | 0.113587 | 0.4316 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.858625 | 0.330029 | 0.3844 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.648050 | 0.330925 | 0.5106 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.944275 | 0.439517 | 0.4655 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.572871 | 0.036638 | 0.0640 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.094133 | 0.203604 | 2.1629 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.097267 | 0.128250 | 1.3185 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 2.824279 | 0.061233 | 0.0217 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 1.404154 | 0.035854 | 0.0255 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.158458 | 0.005400 | 0.0341 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.229271 | 0.005204 | 0.0227 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.490250 | 0.015837 | 0.0323 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.181842 | 0.186317 | 1.0246 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.473975 | 2.077525 | 4.3832 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.079863 | 0.328946 | 4.1189 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.076800 | 0.307225 | 4.0003 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.215567 | 0.927696 | 4.3035 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.999417 | 0.507729 | 0.5080 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 1.343500 | 0.725492 | 0.5400 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.488237 | 0.784108 | 0.5269 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.237779 | 0.816908 | 3.4356 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.353204 | 0.534221 | 1.5125 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 1080x1920 | 7.520925 | 7.228350 | 0.9611 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 479x641 | 1.055371 | 1.046546 | 0.9916 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 480x640 | 1.047617 | 1.028896 | 0.9821 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 720x1280 | 3.122971 | 3.057146 | 0.9789 | Projective U8 C3 sampling with exact bilinear table |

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
