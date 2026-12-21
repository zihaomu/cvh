# cvh vs OpenCV Benchmark Report (full)

Generated at (UTC): `2026-12-21 07:10:36Z`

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
- CPU: `Intel(R) Xeon(R) 6975P-C`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `auto.csv`; metadata: `auto.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.8715`; median: `0.9806`.
- CVH faster: `140`; OpenCV faster or equal: `229`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.9605 | 0.9978 | 74 | 109 |
| imgproc | 186 | 0.7920 | 0.7963 | 66 | 120 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | CVH `~5.57x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~1.20x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.49x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~1.07x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.17x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.53x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.36x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.40x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~1.20x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.9878 | OpenCV `1.01x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.9784 | OpenCV `1.02x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 1.0023 | CVH `1.00x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9883 | OpenCV `1.01x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.9859 | OpenCV `1.01x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.9872 | OpenCV `1.01x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.8012 | OpenCV `1.25x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.8734 | OpenCV `1.15x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3465 | OpenCV `2.89x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.3774 | CVH `1.38x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.9888 | OpenCV `1.01x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 2.9364 | CVH `2.94x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.7273 | OpenCV `1.37x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 0.9942 | OpenCV `1.01x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.8500 | OpenCV `1.18x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.5649 | CVH `2.56x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 5.4018 | CVH `5.40x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 2.7296 | CVH `2.73x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 5.9960 | CVH `6.00x` |
| GEMM | gemm_nn, gemm_nn_packed_b | avx2 | avx2 | 10 | 5.5667 | CVH `5.57x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.1143 | CVH `1.11x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0447 | CVH `1.04x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 1.7173 | CVH `1.72x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.4333 | OpenCV `2.31x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.7373 | OpenCV `1.36x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0114 | CVH `1.01x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.9978 | OpenCV `1.00x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0029 | CVH `1.00x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1094 | OpenCV `9.14x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.5937 | OpenCV `1.68x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.1752 | CVH `1.18x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.9854 | OpenCV `1.01x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.3978 | OpenCV `2.51x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.1225 | OpenCV `8.16x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9871 | OpenCV `1.01x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.5873 | OpenCV `1.70x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.5883 | OpenCV `1.70x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 4.2135 | CVH `4.21x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.9946 | OpenCV `1.01x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.4432 | OpenCV `2.26x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.5871 | OpenCV `1.70x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.7016 | CVH `1.70x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.8550 | OpenCV `1.17x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.7475 | OpenCV `1.34x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1780 | OpenCV `5.62x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3663 | OpenCV `2.73x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 0.9806 | OpenCV `1.02x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.1514 | CVH `1.15x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.0251 | CVH `1.03x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 1.1172 | CVH `1.12x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.7193 | OpenCV `1.39x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.9989 | OpenCV `1.00x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.2477 | OpenCV `4.04x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.9759 | OpenCV `1.02x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.3946 | OpenCV `2.53x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 4.0990 | CVH `4.10x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.8313 | CVH `1.83x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.7515 | OpenCV `1.33x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0197 | CVH `1.02x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4694 | OpenCV `2.13x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.5124 | OpenCV `1.95x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.4784 | OpenCV `2.09x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.4213 | OpenCV `2.37x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.2837 | OpenCV `3.52x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0418 | OpenCV `23.89x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.1810 | CVH `1.18x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.7398 | OpenCV `1.35x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.1618 | OpenCV `6.18x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.3842 | OpenCV `2.60x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 4.4941 | CVH `4.49x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.4120 | OpenCV `2.43x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 1.3286 | CVH `1.33x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4577 | OpenCV `2.18x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 7.6316 | CVH `7.63x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.6749 | OpenCV `1.48x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4228 | OpenCV `2.37x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7688 | OpenCV `1.30x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.6826 | CVH `1.68x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.7564 | OpenCV `1.32x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.7551 | OpenCV `1.32x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.8641 | OpenCV `1.16x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 5.0561 | CVH `5.06x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | avx2, opencv_ui, scalar | avx2, unknown | 17 | 0.3532 | OpenCV `2.83x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | avx2 | avx2 | 1 | 0.6258 | OpenCV `1.60x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0909 | OpenCV `11.00x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4186 | OpenCV `2.39x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8981 | OpenCV `1.11x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4198 | OpenCV `2.38x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.5344 | CVH `1.53x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7799 | OpenCV `1.28x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | avx2, opencv_ui | avx2, unknown | 10 | 1.4567 | CVH `1.46x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.5835 | CVH `1.58x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.6504 | CVH `1.65x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9995 | OpenCV `1.00x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.5284 | CVH `3.53x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.4669 | CVH `2.47x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 7.9232 | CVH `7.92x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.7082 | CVH `1.71x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 2.3125 | CVH `2.31x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7290 | OpenCV `1.37x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.0582 | OpenCV `17.19x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.2855 | CVH `2.29x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.8330 | CVH `2.83x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4916 | OpenCV `2.03x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5782 | OpenCV `1.73x` |
| MATCH_TEMPLATE | correlation_four_columns | avx2 | avx2 | 4 | 1.1999 | CVH `1.20x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.9340 | OpenCV `1.07x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 7.9176 | CVH `7.92x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 1.4878 | CVH `1.49x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.4154 | OpenCV `2.41x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.8183 | OpenCV `1.22x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | opencv_ui, scalar | unknown | 10 | 0.5533 | OpenCV `1.81x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1395 | OpenCV `7.17x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7418 | OpenCV `1.35x` |
| SOBEL | derivative_convolve | opencv_ui, scalar | unknown | 6 | 0.1799 | OpenCV `5.56x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.2705 | OpenCV `3.70x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.3109 | CVH `1.31x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 2.0031 | CVH `2.00x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.1082 | CVH `1.11x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9068 | OpenCV `1.10x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.7392 | CVH `1.74x` |
| WARP_PERSPECTIVE | projective_c3_table | avx2 | avx2 | 4 | 1.1175 | CVH `1.12x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.071679 | 0.070808 | 0.9878 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.839229 | 0.838877 | 0.9996 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.119996 | 0.117693 | 0.9808 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118135 | 0.118038 | 0.9992 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.371779 | 0.373040 | 1.0034 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.511069 | 2.512760 | 1.0007 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.371591 | 0.372271 | 1.0018 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.372138 | 0.372704 | 1.0015 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.116483 | 1.117521 | 1.0009 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.208509 | 0.207907 | 0.9971 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009611 | 0.007159 | 0.7449 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.007918 | 0.008130 | 1.0268 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.068907 | 0.067049 | 0.9730 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.628103 | 0.628406 | 1.0005 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.071392 | 0.069728 | 0.9767 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.069198 | 0.067634 | 0.9774 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.277689 | 0.279911 | 1.0080 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.071708 | 0.071875 | 1.0023 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.022337 | 0.022075 | 0.9883 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.071700 | 0.070692 | 0.9859 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.072806 | 0.071871 | 0.9872 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.009162 | 0.007341 | 0.8012 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005666 | 0.004948 | 0.8734 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.457159 | 0.158409 | 0.3465 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.019557 | 0.026937 | 1.3774 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.153841 | 0.152124 | 0.9888 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070226 | 0.206209 | 2.9364 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003649 | 0.002654 | 0.7273 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.838926 | 0.838706 | 0.9997 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.120047 | 0.117526 | 0.9790 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118234 | 0.118080 | 0.9987 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.371187 | 0.372676 | 1.0040 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.512839 | 2.516375 | 1.0014 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.371185 | 0.371631 | 1.0012 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.371826 | 0.372384 | 1.0015 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.116039 | 1.118351 | 1.0021 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.409216 | 0.408377 | 0.9980 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.061451 | 0.059157 | 0.9627 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.059671 | 0.059313 | 0.9940 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.181089 | 0.181698 | 1.0034 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.229591 | 1.226950 | 0.9979 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.186261 | 0.180458 | 0.9688 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.180778 | 0.179931 | 0.9953 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.545823 | 0.546028 | 1.0004 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.150798 | 0.128175 | 0.8500 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.022733 | 0.058308 | 2.5649 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010633 | 0.085977 | 8.0861 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.272761 | 0.691475 | 2.5351 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011288 | 0.086792 | 7.6891 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.054620 | 0.149088 | 2.7296 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.054739 | 0.328220 | 5.9960 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.036093 | 0.189850 | 5.2600 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.288578 | 2.006930 | 6.9545 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.034917 | 0.168263 | 4.8190 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.018656 | 0.115115 | 6.1704 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.291993 | 16.187132 | 7.0625 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.036068 | 0.174553 | 4.8395 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.287759 | 1.657032 | 5.7584 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.035929 | 0.173043 | 4.8162 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.018625 | 0.090802 | 4.8751 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.341631 | 13.311899 | 5.6849 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000021 | 0.000023 | 1.1143 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006736 | 0.007037 | 1.0447 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033644 | 0.057775 | 1.7173 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.554084 | 0.240104 | 0.4333 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.232380 | 0.171325 | 0.7373 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.138190 | 0.138176 | 0.9999 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005788 | 0.005793 | 1.0009 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005779 | 0.005779 | 1.0000 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.031592 | 0.033027 | 1.0454 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.349114 | 0.348556 | 0.9984 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.024445 | 0.022230 | 0.9094 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.023059 | 0.025543 | 1.1077 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.151297 | 0.149126 | 0.9857 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.135961 | 0.135201 | 0.9944 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005686 | 0.005699 | 1.0023 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005687 | 0.005807 | 1.0211 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.021596 | 0.021469 | 0.9941 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000011 | 0.000001 | 0.1114 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000012 | 0.000001 | 0.1113 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000012 | 0.000001 | 0.1039 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000011 | 0.000001 | 0.1114 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000033 | 0.000019 | 0.5937 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000033 | 0.000019 | 0.5938 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000033 | 0.000019 | 0.5938 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000033 | 0.000019 | 0.5937 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.041758 | 0.046874 | 1.1225 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005198 | 0.006512 | 1.2529 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005248 | 0.006523 | 1.2431 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.015286 | 0.016675 | 1.0909 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.071703 | 0.070653 | 0.9854 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.422440 | 0.168051 | 0.3978 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 1.011246 | 0.123917 | 0.1225 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.071611 | 0.070689 | 0.9871 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039631 | 0.023274 | 0.5873 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039607 | 0.023301 | 0.5883 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.042604 | 0.179511 | 4.2135 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.838045 | 0.838281 | 1.0003 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.120043 | 0.117630 | 0.9799 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118096 | 0.117923 | 0.9985 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.372106 | 0.372198 | 1.0002 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.514315 | 2.515541 | 1.0005 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.371688 | 0.371921 | 1.0006 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.372215 | 0.371801 | 0.9989 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.116613 | 1.118144 | 1.0014 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.208544 | 0.208086 | 0.9978 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.019684 | 0.019779 | 1.0049 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.020063 | 0.019848 | 0.9893 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.073671 | 0.072239 | 0.9806 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.627831 | 0.628535 | 1.0011 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.076529 | 0.072809 | 0.9514 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.072277 | 0.073041 | 1.0106 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.278686 | 0.278294 | 0.9986 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.084527 | 0.049080 | 0.5806 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.039387 | 0.008688 | 0.2206 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.091395 | 0.049610 | 0.5428 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.052077 | 0.020185 | 0.3876 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.075745 | 0.049944 | 0.6594 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.043302 | 0.018479 | 0.4267 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.101877 | 0.054505 | 0.5350 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.115862 | 0.065602 | 0.5662 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.109213 | 0.063378 | 0.5803 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.104333 | 0.070502 | 0.6757 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.012123 | 0.020629 | 1.7016 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.063121 | 0.053970 | 0.8550 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.501835 | 0.375143 | 0.7475 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 2.869676 | 0.534294 | 0.1862 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 3.301775 | 0.561957 | 0.1702 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.130318 | 0.032143 | 0.2466 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.125087 | 0.256602 | 0.2281 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.390103 | 0.340694 | 0.8733 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057035 | 0.010970 | 0.1923 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.031632 | 0.024578 | 0.7770 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.032379 | 0.024741 | 0.7641 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.056125 | 0.024701 | 0.4401 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.056902 | 0.010892 | 0.1914 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.047094 | 0.009580 | 0.2034 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.052945 | 0.682422 | 12.8893 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.052982 | 0.681636 | 12.8654 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.055705 | 0.682854 | 12.2585 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.046030 | 0.009512 | 0.2067 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.203164 | 0.233931 | 1.1514 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.209182 | 0.214429 | 1.0251 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005901 | 0.006592 | 1.1172 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.418547 | 0.301073 | 0.7193 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.372297 | 0.371897 | 0.9989 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.240327 | 0.059530 | 0.2477 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.838431 | 0.838375 | 0.9999 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.120071 | 0.117616 | 0.9796 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.118100 | 0.117888 | 0.9982 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.371861 | 0.372475 | 1.0017 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.513046 | 2.514320 | 1.0005 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.371717 | 0.371707 | 1.0000 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.371851 | 0.372105 | 1.0007 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.116686 | 1.117992 | 1.0012 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.208501 | 0.207726 | 0.9963 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010091 | 0.007170 | 0.7105 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.007951 | 0.008104 | 1.0193 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.068829 | 0.068635 | 0.9972 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.628232 | 0.629141 | 1.0014 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.071569 | 0.069643 | 0.9731 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070250 | 0.068858 | 0.9802 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.279109 | 0.279842 | 1.0026 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.422768 | 0.166804 | 0.3946 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000002 | 0.000008 | 4.0990 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.054680 | 0.100137 | 1.8313 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 1.200574 | 1.196730 | 0.9968 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.094943 | 0.082210 | 0.8659 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.119277 | 0.117622 | 0.9861 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.502972 | 0.502003 | 0.9981 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.245526 | 4.223884 | 0.9949 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.637978 | 0.279274 | 0.4377 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.664452 | 0.352334 | 0.5303 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.937613 | 2.163813 | 1.1167 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.220248 | 0.220067 | 0.9992 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.016866 | 0.016778 | 0.9948 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.016998 | 0.016612 | 0.9773 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.070942 | 0.060771 | 0.8566 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.582667 | 1.353514 | 0.5241 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.345455 | 0.150546 | 0.4358 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.347608 | 0.156297 | 0.4496 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.148851 | 0.635513 | 0.5532 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005872 | 0.005987 | 1.0197 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.048179 | 0.022616 | 0.4694 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.060034 | 0.030760 | 0.5124 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.047819 | 0.022877 | 0.4784 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.054520 | 0.022968 | 0.4213 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.895209 | 0.253966 | 0.2837 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 7.479399 | 0.313014 | 0.0418 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.915739 | 2.262527 | 1.1810 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.025493 | 0.018860 | 0.7398 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.802172 | 0.615221 | 0.1618 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 2.131343 | 0.818870 | 0.3842 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.002168 | 0.009743 | 4.4941 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 1.158925 | 0.297050 | 0.2563 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.176464 | 0.042055 | 0.2383 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.175268 | 0.040203 | 0.2294 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.508594 | 0.117842 | 0.2317 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.099691 | 0.118595 | 1.1896 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.282196 | 0.450164 | 1.5952 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.393590 | 0.741253 | 1.8833 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.511471 | 0.117069 | 0.2289 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.567685 | 0.121651 | 0.2143 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.688300 | 0.170599 | 0.2479 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.055790 | 0.074120 | 1.3286 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.044902 | 0.020552 | 0.4577 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 3.803129 | 29.541672 | 7.7677 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.582295 | 4.345661 | 7.4630 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.574461 | 4.345891 | 7.5652 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 1.684376 | 13.027654 | 7.7344 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000360 | 0.000202 | 0.5631 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000274 | 0.000226 | 0.8239 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000143 | 0.000121 | 0.8454 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000526 | 0.000278 | 0.5289 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.121640 | 0.051433 | 0.4228 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.348335 | 0.267795 | 0.7688 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.011297 | 0.019008 | 1.6826 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.231755 | 0.175290 | 0.7564 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.235576 | 0.177873 | 0.7551 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.142755 | 0.136994 | 0.9596 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.011901 | 0.008599 | 0.7225 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.011765 | 0.008568 | 0.7283 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.032917 | 0.028143 | 0.8550 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.059637 | 0.051077 | 0.8565 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.254017 | 0.249699 | 0.9830 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.338879 | 0.333917 | 0.9854 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.030540 | 0.026611 | 0.8714 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.059896 | 0.051569 | 0.8610 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000643 | 0.003252 | 5.0561 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.309521 | 0.037222 | 0.1203 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.189533 | 0.162681 | 0.8583 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.174538 | 0.482129 | 0.4105 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.171200 | 0.074940 | 0.4377 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.171057 | 0.068180 | 0.3986 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.522057 | 0.212035 | 0.4062 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.171799 | 0.075528 | 0.4396 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.627497 | 0.096704 | 0.1541 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.253399 | 0.247227 | 0.9756 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.137202 | 0.026667 | 0.1944 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 2.209599 | 0.132411 | 0.0599 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.609532 | 0.562368 | 0.9226 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.304290 | 0.068443 | 0.2249 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420p:decode=avx2;rows=2;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.134794 | 0.076561 | 0.5680 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.128393 | 0.080368 | 0.6260 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv444:decode=opencv_ui;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.563114 | 0.134808 | 0.2394 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv422packed:decode=avx2;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.177455 | 0.089857 | 0.5064 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.128627 | 0.080491 | 0.6258 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.292848 | 0.117546 | 0.0909 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.407906 | 0.194755 | 0.4774 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.064481 | 0.030059 | 0.4662 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.061874 | 0.022356 | 0.3613 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.165579 | 0.062746 | 0.3790 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.148038 | 0.055992 | 0.3782 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.197774 | 0.092278 | 0.4666 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.161992 | 0.145489 | 0.8981 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.409399 | 0.195821 | 0.4783 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.064734 | 0.030139 | 0.4656 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.060957 | 0.022519 | 0.3694 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.161967 | 0.061435 | 0.3793 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.146533 | 0.054368 | 0.3710 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.196378 | 0.092801 | 0.4726 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.403413 | 0.797951 | 1.9780 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.067934 | 0.117582 | 1.7308 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.068059 | 0.117784 | 1.7306 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.182858 | 0.346055 | 1.8925 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.094608 | 0.072734 | 0.7688 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.258651 | 0.281177 | 1.0871 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.342501 | 0.370748 | 1.0825 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.180244 | 0.345125 | 1.9148 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.180751 | 0.347712 | 1.9237 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.241158 | 0.466808 | 1.9357 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.097547 | 0.076076 | 0.7799 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 1 | continuous | 1080x1920 | 0.382467 | 0.785490 | 2.0537 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 1 | continuous | 479x641 | 0.076021 | 0.106940 | 1.4067 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.065748 | 0.106307 | 1.6169 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 1 | continuous | 720x1280 | 0.163737 | 0.296054 | 1.8081 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.137113 | 0.127043 | 0.9266 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.411735 | 0.419031 | 1.0177 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.552076 | 0.603633 | 1.0934 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.173098 | 0.286369 | 1.6544 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.219930 | 0.361179 | 1.6422 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.238330 | 0.433391 | 1.8184 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000165 | 0.000262 | 1.5835 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000086 | 0.000143 | 1.6504 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.002225 | 0.002224 | 0.9995 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000302 | 0.001065 | 3.5284 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000293 | 0.000723 | 2.4669 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.419224 | 2.191139 | 5.2267 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.026423 | 0.323596 | 12.2467 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.028099 | 0.327632 | 11.6597 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.185332 | 0.978658 | 5.2806 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000049 | 0.000084 | 1.7082 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000011 | 2.3125 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000115 | 0.000084 | 0.7290 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.480316 | 0.027938 | 0.0582 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000042 | 0.000096 | 2.2855 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000006 | 0.000016 | 2.8330 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.473429 | 0.232714 | 0.4916 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.848574 | 0.493611 | 0.5817 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.123795 | 0.071654 | 0.5788 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.127688 | 0.072206 | 0.5655 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.378823 | 0.218469 | 0.5767 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.375531 | 0.217995 | 0.5805 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.502085 | 0.294340 | 0.5862 |  |
| MATCH_TEMPLATE | METHOD_0 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.413204 | 1.624928 | 1.1498 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.469252 | 1.722726 | 1.1725 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.294454 | 1.541375 | 1.1908 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.436300 | 1.854507 | 1.2912 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.417114 | 0.389566 | 0.9340 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.008484 | 0.067171 | 7.9176 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.211586 | 0.314798 | 1.4878 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.596923 | 0.247964 | 0.4154 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 4.766453 | 5.918982 | 1.2418 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.631189 | 0.913908 | 1.4479 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.925775 | 0.889699 | 0.9610 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.285170 | 2.649474 | 1.1594 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 11.347870 | 6.528891 | 0.5753 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 1.625172 | 0.976946 | 0.6011 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.862115 | 0.961516 | 0.5164 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 5.188088 | 2.914349 | 0.5617 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.198248 | 0.119032 | 0.6004 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.706668 | 0.360702 | 0.5104 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.821931 | 0.262311 | 0.3191 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.885796 | 0.262300 | 0.2961 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.481795 | 0.351194 | 0.7289 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.066856 | 0.042792 | 0.6401 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.065434 | 0.040125 | 0.6132 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.233655 | 0.175157 | 0.7496 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.165349 | 0.107147 | 0.6480 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.166375 | 0.111140 | 0.6680 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.562311 | 0.078440 | 0.1395 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.712359 | 0.609728 | 0.8559 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.103001 | 0.087953 | 0.8539 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.102368 | 0.086786 | 0.8478 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.299655 | 0.256176 | 0.8549 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.175243 | 0.099214 | 0.5661 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.630579 | 0.333954 | 0.5296 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.840073 | 0.458476 | 0.5458 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.308835 | 0.251011 | 0.8128 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.312705 | 0.259754 | 0.8307 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.417352 | 0.359947 | 0.8625 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 3.733969 | 0.655211 | 0.1755 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.562535 | 0.084777 | 0.1507 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.561352 | 0.077227 | 0.1376 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 1.670606 | 0.289810 | 0.1735 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.318852 | 0.291905 | 0.2213 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.636851 | 0.396719 | 0.2424 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.239486 | 0.064770 | 0.2705 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.193482 | 0.253629 | 1.3109 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.158549 | 0.317590 | 2.0031 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.248855 | 0.247633 | 0.9951 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.137373 | 0.135983 | 0.9899 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005968 | 0.007577 | 1.2696 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006063 | 0.007576 | 1.2495 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.023020 | 0.024618 | 1.0694 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.537390 | 0.487309 | 0.9068 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.873359 | 4.214381 | 4.8255 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.150787 | 0.641914 | 4.2571 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.150114 | 0.625729 | 4.1684 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.407073 | 1.879497 | 4.6171 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.971009 | 0.809753 | 0.4108 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 2.514148 | 1.164034 | 0.4630 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 2.788867 | 1.648515 | 0.5911 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.440724 | 0.919660 | 2.0867 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.511565 | 0.802857 | 1.5694 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 1080x1920 | 9.999755 | 11.082346 | 1.1083 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 479x641 | 1.458844 | 1.643691 | 1.1267 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 480x640 | 1.453305 | 1.612998 | 1.1099 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 720x1280 | 4.319584 | 4.860986 | 1.1253 | Projective U8 C3 sampling with exact bilinear table |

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
