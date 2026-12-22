# cvh vs OpenCV Benchmark Report (full)

Generated at (UTC): `2026-12-22 03:29:47Z`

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
- CVH commit: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `auto.csv`; metadata: `auto.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.9106`; median: `0.9898`.
- CVH faster: `167`; OpenCV faster or equal: `202`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 1.0009 | 1.0008 | 97 | 86 |
| imgproc | 186 | 0.8297 | 0.8455 | 70 | 116 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | CVH `~5.57x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~1.20x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.32x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~1.08x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.34x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.63x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.35x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.39x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~1.19x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.9865 | OpenCV `1.01x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.9798 | OpenCV `1.02x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.9885 | OpenCV `1.01x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9913 | OpenCV `1.01x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.9655 | OpenCV `1.04x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 1.0220 | CVH `1.02x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.7992 | OpenCV `1.25x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.8761 | OpenCV `1.14x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3479 | OpenCV `2.87x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2824 | CVH `1.28x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.9895 | OpenCV `1.01x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 2.8379 | CVH `2.84x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.7268 | OpenCV `1.38x` |
| DIVIDE | opencv_ui | opencv_ui | unknown | 16 | 0.9923 | OpenCV `1.01x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.8257 | OpenCV `1.21x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.5675 | CVH `2.57x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 5.5838 | CVH `5.58x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 2.7227 | CVH `2.72x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 5.8553 | CVH `5.86x` |
| GEMM | gemm_nn, gemm_nn_packed_b | avx2 | avx2 | 10 | 5.5688 | CVH `5.57x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.1393 | CVH `1.14x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0350 | CVH `1.04x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 1.7084 | CVH `1.71x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.4326 | OpenCV `2.31x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.6999 | OpenCV `1.43x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0216 | CVH `1.02x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.9830 | OpenCV `1.02x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0151 | CVH `1.02x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.0969 | OpenCV `10.32x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.6394 | OpenCV `1.56x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.2361 | CVH `1.24x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.0132 | CVH `1.01x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.4221 | OpenCV `2.37x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.1284 | OpenCV `7.79x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9811 | OpenCV `1.02x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.6089 | OpenCV `1.64x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.6108 | OpenCV `1.64x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 4.0664 | CVH `4.07x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 1.0029 | CVH `1.00x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.4561 | OpenCV `2.19x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.6084 | OpenCV `1.64x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.7543 | CVH `1.75x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.8549 | OpenCV `1.17x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.6996 | OpenCV `1.43x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1779 | OpenCV `5.62x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3658 | OpenCV `2.73x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 0.8563 | OpenCV `1.17x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.1271 | CVH `1.13x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.0641 | CVH `1.06x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 1.1131 | CVH `1.11x` |
| ROTATE | phase1_public_header | avx2 | avx2 | 1 | 2.2576 | CVH `2.26x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.9962 | OpenCV `1.00x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.2484 | OpenCV `4.03x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.9800 | OpenCV `1.02x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.4198 | OpenCV `2.38x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 4.2435 | CVH `4.24x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.9256 | CVH `1.93x` |
| TRANSPOSE | transpose_interleaved_c3, transpose_tiled | avx2, opencv_ui | avx2, unknown | 16 | 1.1663 | CVH `1.17x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0157 | CVH `1.02x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.4799 | OpenCV `2.08x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.5183 | OpenCV `1.93x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.4908 | OpenCV `2.04x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.4410 | OpenCV `2.27x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.2804 | OpenCV `3.57x` |
| APPLY_COLOR_MAP | colormap_lut256 | scalar | unknown | 1 | 2.4294 | CVH `2.43x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.1830 | CVH `1.18x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.7425 | OpenCV `1.35x` |
| BILATERAL_FILTER | bilateral_gray_d5_lut | scalar | unknown | 1 | 0.2314 | OpenCV `4.32x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.3815 | OpenCV `2.62x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 4.5610 | CVH `4.56x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.4006 | OpenCV `2.50x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 1.3064 | CVH `1.31x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4997 | OpenCV `2.00x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 7.4889 | CVH `7.49x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.6690 | OpenCV `1.49x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4138 | OpenCV `2.42x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7046 | OpenCV `1.42x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.6942 | CVH `1.69x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.7383 | OpenCV `1.35x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.7577 | OpenCV `1.32x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.8467 | OpenCV `1.18x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 5.1373 | CVH `5.14x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | avx2, opencv_ui, scalar | avx2, unknown | 17 | 0.3743 | OpenCV `2.67x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | avx2 | avx2 | 1 | 0.9395 | OpenCV `1.06x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0997 | OpenCV `10.03x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4205 | OpenCV `2.38x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8859 | OpenCV `1.13x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.4227 | OpenCV `2.37x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.5329 | CVH `1.53x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7944 | OpenCV `1.26x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | avx2, opencv_ui | avx2, unknown | 10 | 1.4939 | CVH `1.49x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.6346 | CVH `1.63x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.6545 | CVH `1.65x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9864 | OpenCV `1.01x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.5049 | CVH `3.50x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.5074 | CVH `2.51x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 7.7808 | CVH `7.78x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.7246 | CVH `1.72x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 2.2632 | CVH `2.26x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7249 | OpenCV `1.38x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.0582 | OpenCV `17.19x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0703 | CVH `2.07x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.8377 | CVH `2.84x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4887 | OpenCV `2.05x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5780 | OpenCV `1.73x` |
| MATCH_TEMPLATE | correlation_four_columns | avx2 | avx2 | 4 | 1.2035 | CVH `1.20x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.9430 | OpenCV `1.06x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 7.9587 | CVH `7.96x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 1.4787 | CVH `1.48x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.4147 | OpenCV `2.41x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | avx2, scalar | avx2, unknown | 8 | 1.1845 | CVH `1.18x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | opencv_ui, scalar | unknown | 10 | 0.5489 | OpenCV `1.82x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1370 | OpenCV `7.30x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7436 | OpenCV `1.34x` |
| SOBEL | derivative_convolve | opencv_ui, scalar | unknown | 6 | 0.1796 | OpenCV `5.57x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.2703 | OpenCV `3.70x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.3105 | CVH `1.31x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 2.0126 | CVH `2.01x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.1493 | CVH `1.15x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.8920 | OpenCV `1.12x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.7421 | CVH `1.74x` |
| WARP_PERSPECTIVE | projective_c3_table | avx2 | avx2 | 4 | 1.1223 | CVH `1.12x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.068823 | 0.067896 | 0.9865 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.848056 | 0.845357 | 0.9968 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118712 | 0.119077 | 1.0031 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.117673 | 0.114564 | 0.9736 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.371191 | 0.375704 | 1.0122 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.519247 | 2.523106 | 1.0015 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.372872 | 0.371769 | 0.9970 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.375765 | 0.372866 | 0.9923 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.120532 | 1.121620 | 1.0010 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.209509 | 0.209101 | 0.9981 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009539 | 0.007158 | 0.7504 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.007696 | 0.007167 | 0.9313 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.068009 | 0.069540 | 1.0225 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.630115 | 0.630421 | 1.0005 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.068992 | 0.069383 | 1.0057 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.066195 | 0.067586 | 1.0210 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.280186 | 0.282436 | 1.0080 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.068720 | 0.067931 | 0.9885 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.023238 | 0.023036 | 0.9913 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.070037 | 0.067621 | 0.9655 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.068745 | 0.070258 | 1.0220 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.009177 | 0.007335 | 0.7992 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005649 | 0.004949 | 0.8761 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.458385 | 0.159470 | 0.3479 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.022400 | 0.028726 | 1.2824 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.153971 | 0.152358 | 0.9895 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.072758 | 0.206478 | 2.8379 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003651 | 0.002654 | 0.7268 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.842486 | 0.842449 | 1.0000 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118799 | 0.119094 | 1.0025 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.117388 | 0.114201 | 0.9728 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.373952 | 0.375977 | 1.0054 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.520311 | 2.525221 | 1.0019 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.372966 | 0.374798 | 1.0049 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.374220 | 0.373449 | 0.9979 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.120425 | 1.122704 | 1.0020 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.412023 | 0.410573 | 0.9965 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.062096 | 0.059145 | 0.9525 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.059117 | 0.059179 | 1.0011 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.181035 | 0.181896 | 1.0048 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.237567 | 1.233871 | 0.9970 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.192261 | 0.180023 | 0.9363 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.181388 | 0.182088 | 1.0039 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.549563 | 0.550100 | 1.0010 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.150131 | 0.123962 | 0.8257 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.022695 | 0.058268 | 2.5675 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010383 | 0.085969 | 8.2795 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.274543 | 0.695246 | 2.5324 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.010395 | 0.086314 | 8.3033 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.054718 | 0.148979 | 2.7227 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.056631 | 0.331591 | 5.8553 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.035433 | 0.190826 | 5.3855 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.287249 | 2.012586 | 7.0064 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.034680 | 0.168514 | 4.8591 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.018846 | 0.114492 | 6.0753 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.296724 | 16.196911 | 7.0522 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 128x128x128 | 0.035799 | 0.173221 | 4.8387 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x256x256 | 0.289442 | 1.658376 | 5.7296 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 256x32x256 | 0.035759 | 0.173634 | 4.8557 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 32x512x64 | 0.018521 | 0.088498 | 4.7784 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | avx2 | avx2 | avx2 | CV_32F | 1 | continuous | 512x512x512 | 2.341116 | 13.288630 | 5.6762 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000020 | 0.000023 | 1.1393 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006805 | 0.007043 | 1.0350 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033788 | 0.057722 | 1.7084 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.555844 | 0.240447 | 0.4326 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.240850 | 0.168571 | 0.6999 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.137404 | 0.139060 | 1.0120 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005784 | 0.005802 | 1.0030 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005784 | 0.005793 | 1.0015 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.032481 | 0.034799 | 1.0714 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.352141 | 0.352235 | 1.0003 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.025198 | 0.024459 | 0.9707 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.024747 | 0.023659 | 0.9560 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.154329 | 0.155264 | 1.0061 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.136406 | 0.132157 | 0.9688 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005682 | 0.005710 | 1.0049 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005681 | 0.006067 | 1.0679 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.023715 | 0.024216 | 1.0211 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000012 | 0.000001 | 0.0974 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000012 | 0.000001 | 0.0974 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000012 | 0.000001 | 0.0974 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000013 | 0.000001 | 0.0954 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000031 | 0.000020 | 0.6394 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000031 | 0.000020 | 0.6394 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000031 | 0.000020 | 0.6394 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000031 | 0.000020 | 0.6394 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.045027 | 0.047605 | 1.0572 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005066 | 0.006493 | 1.2815 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.005169 | 0.006499 | 1.2573 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.015322 | 0.021000 | 1.3706 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.068797 | 0.069707 | 1.0132 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.396069 | 0.167169 | 0.4221 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 0.968823 | 0.124418 | 0.1284 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.068893 | 0.067593 | 0.9811 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.040730 | 0.024799 | 0.6089 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.040693 | 0.024854 | 0.6108 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.043878 | 0.178424 | 4.0664 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.841734 | 0.842435 | 1.0008 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118754 | 0.119133 | 1.0032 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.117436 | 0.113959 | 0.9704 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.376465 | 0.375238 | 0.9967 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.519497 | 2.523251 | 1.0015 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.371862 | 0.373256 | 1.0037 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.372862 | 0.373891 | 1.0028 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.121440 | 1.121959 | 1.0005 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.209187 | 0.209853 | 1.0032 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.019685 | 0.019783 | 1.0050 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.019735 | 0.019784 | 1.0025 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.072783 | 0.075010 | 1.0306 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.632227 | 0.636177 | 1.0062 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.072650 | 0.072747 | 1.0013 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.071187 | 0.071950 | 1.0107 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.280201 | 0.282446 | 1.0080 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.081436 | 0.047631 | 0.5849 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.039473 | 0.009412 | 0.2384 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.085860 | 0.049729 | 0.5792 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.054048 | 0.021070 | 0.3898 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.074261 | 0.048990 | 0.6597 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.045273 | 0.019613 | 0.4332 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.102362 | 0.056933 | 0.5562 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.116696 | 0.067341 | 0.5771 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.110224 | 0.067401 | 0.6115 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.104681 | 0.073057 | 0.6979 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.012500 | 0.021929 | 1.7543 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.063108 | 0.053953 | 0.8549 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.531177 | 0.371591 | 0.6996 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 2.878215 | 0.535171 | 0.1859 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 3.311218 | 0.563615 | 0.1702 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.130725 | 0.031973 | 0.2446 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.128181 | 0.257242 | 0.2280 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.389141 | 0.341659 | 0.8780 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.060800 | 0.012044 | 0.1981 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.034100 | 0.016500 | 0.4839 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.035114 | 0.016223 | 0.4620 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.059813 | 0.016392 | 0.2741 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.060814 | 0.012052 | 0.1982 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.048040 | 0.010044 | 0.2091 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.052987 | 0.684808 | 12.9240 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.053455 | 0.683441 | 12.7854 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.056346 | 0.684300 | 12.1446 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.047762 | 0.010035 | 0.2101 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.207640 | 0.234030 | 1.1271 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.202637 | 0.215629 | 1.0641 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005906 | 0.006574 | 1.1131 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | avx2 | avx2 | rotate90_cw:transpose=avx2;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.133227 | 0.300774 | 2.2576 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.374728 | 0.373289 | 0.9962 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.240375 | 0.059714 | 0.2484 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.841573 | 0.841186 | 0.9995 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.118653 | 0.119038 | 1.0032 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.117352 | 0.114542 | 0.9761 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.374738 | 0.376695 | 1.0052 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.521407 | 2.526372 | 1.0020 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.372733 | 0.373988 | 1.0034 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.374714 | 0.375809 | 1.0029 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 1.122028 | 1.122135 | 1.0001 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.209690 | 0.208688 | 0.9952 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009516 | 0.007162 | 0.7526 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.007701 | 0.007189 | 0.9335 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.067242 | 0.068614 | 1.0204 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.631147 | 0.633962 | 1.0045 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.067965 | 0.069389 | 1.0210 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.066097 | 0.066150 | 1.0008 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.280155 | 0.279082 | 0.9962 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.396837 | 0.166608 | 0.4198 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000002 | 0.000008 | 4.2435 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.054731 | 0.105389 | 1.9256 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 1080x1920 | 1.202745 | 1.209389 | 1.0055 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 479x641 | 0.097888 | 0.084428 | 0.8625 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 480x640 | 0.121211 | 0.112767 | 0.9303 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_32F | 1 | continuous | 720x1280 | 0.507183 | 0.506154 | 0.9980 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 1080x1920 | 3.069751 | 4.276091 | 1.3930 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 479x641 | 0.420687 | 0.282686 | 0.6720 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.406872 | 0.354343 | 0.8709 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=4x2;tail=scalar | CV_32F | 3 | continuous | 720x1280 | 1.455289 | 2.189502 | 1.5045 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 1080x1920 | 0.222114 | 0.219847 | 0.9898 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 479x641 | 0.016877 | 0.016555 | 0.9809 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 480x640 | 0.017062 | 0.016516 | 0.9681 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | opencv_ui | unknown | transpose:tiled | CV_8U | 1 | continuous | 720x1280 | 0.071951 | 0.062772 | 0.8724 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 0.723930 | 1.362748 | 1.8824 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.084919 | 0.152803 | 1.7994 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.067493 | 0.163043 | 2.4157 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | avx2 | avx2 | transpose:c3;block=8x8;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 0.360344 | 0.637775 | 1.7699 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005811 | 0.005902 | 1.0157 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.050609 | 0.024286 | 0.4799 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.060181 | 0.031190 | 0.5183 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.050708 | 0.024886 | 0.4908 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.057049 | 0.025158 | 0.4410 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.897216 | 0.251540 | 0.2804 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | colormap_lut256 | scalar | unknown | colormap_lut256 | CV_8U | 1 | continuous | 480x640 | 0.130825 | 0.317825 | 2.4294 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.915371 | 2.265849 | 1.1830 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.025466 | 0.018908 | 0.7425 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_gray_d5_lut | scalar | unknown | bilateral:disk13;weights=distance_lut | CV_8U | 1 | continuous | 480x640 | 2.666657 | 0.616954 | 0.2314 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 2.155205 | 0.822312 | 0.3815 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.002137 | 0.009745 | 4.5610 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 1.162624 | 0.295761 | 0.2544 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.177175 | 0.038173 | 0.2155 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.175105 | 0.038170 | 0.2180 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.509863 | 0.121478 | 0.2383 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.100383 | 0.118530 | 1.1808 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.282952 | 0.445082 | 1.5730 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.399794 | 0.682518 | 1.7072 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.513885 | 0.114061 | 0.2220 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.573642 | 0.120816 | 0.2106 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.693384 | 0.175117 | 0.2526 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.056382 | 0.073659 | 1.3064 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.042481 | 0.021228 | 0.4997 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 3.820290 | 29.154883 | 7.6316 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.582528 | 4.281236 | 7.3494 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.575439 | 4.281344 | 7.4401 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 1.709672 | 12.886662 | 7.5375 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000361 | 0.000200 | 0.5555 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000275 | 0.000224 | 0.8137 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000141 | 0.000119 | 0.8436 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000525 | 0.000276 | 0.5253 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.125856 | 0.052083 | 0.4138 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.380552 | 0.268154 | 0.7046 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.011300 | 0.019144 | 1.6942 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.235370 | 0.173776 | 0.7383 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.235103 | 0.178134 | 0.7577 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.144075 | 0.137364 | 0.9534 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.012054 | 0.008652 | 0.7177 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.011643 | 0.008629 | 0.7412 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.035866 | 0.031285 | 0.8723 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.059859 | 0.051291 | 0.8569 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.256816 | 0.249465 | 0.9714 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.339747 | 0.334254 | 0.9838 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.033057 | 0.023632 | 0.7149 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.059285 | 0.051219 | 0.8639 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000633 | 0.003252 | 5.1373 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.309428 | 0.037058 | 0.1198 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.186836 | 0.162552 | 0.8700 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.179661 | 0.487759 | 0.4135 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.171792 | 0.075658 | 0.4404 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.171942 | 0.068180 | 0.3965 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.522883 | 0.215194 | 0.4116 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.171779 | 0.075087 | 0.4371 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.636557 | 0.097147 | 0.1526 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.253661 | 0.247622 | 0.9762 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.139096 | 0.026618 | 0.1914 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 2.214255 | 0.132535 | 0.0599 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.611715 | 0.562992 | 0.9204 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.305019 | 0.068511 | 0.2246 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420p:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.086464 | 0.077603 | 0.8975 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.086246 | 0.081411 | 0.9439 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | opencv_ui | unknown | cvtcolor_yuv444:decode=opencv_ui;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.565235 | 0.135016 | 0.2389 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | avx2 | avx2 | yuv422packed:decode=avx2;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.159475 | 0.091808 | 0.5757 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | avx2 | avx2 | yuv420sp:decode=avx2;rows=2;pack=even_odd;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.086804 | 0.081549 | 0.9395 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.188496 | 0.118442 | 0.0997 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.411936 | 0.196859 | 0.4779 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.063796 | 0.028932 | 0.4535 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.061513 | 0.021831 | 0.3549 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.164830 | 0.063858 | 0.3874 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.148824 | 0.057832 | 0.3886 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.198992 | 0.094939 | 0.4771 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.164543 | 0.145775 | 0.8859 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.411722 | 0.195637 | 0.4752 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.063543 | 0.029397 | 0.4626 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.061335 | 0.021308 | 0.3474 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.165271 | 0.063233 | 0.3826 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.148146 | 0.059941 | 0.4046 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.197897 | 0.095449 | 0.4823 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.407907 | 0.801675 | 1.9653 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.067437 | 0.117272 | 1.7390 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.066773 | 0.115955 | 1.7365 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.182181 | 0.347114 | 1.9053 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.094285 | 0.070904 | 0.7520 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.259071 | 0.282236 | 1.0894 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.340328 | 0.371448 | 1.0914 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.181482 | 0.344872 | 1.9003 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.183042 | 0.347966 | 1.9010 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.239444 | 0.469566 | 1.9611 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.098124 | 0.077949 | 0.7944 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 1080x1920 | 0.388865 | 0.793291 | 2.0400 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 479x641 | 0.069446 | 0.107394 | 1.5464 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 480x640 | 0.066568 | 0.106484 | 1.5996 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 1 | continuous | 720x1280 | 0.166051 | 0.303438 | 1.8274 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.143989 | 0.128681 | 0.8937 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.412906 | 0.418755 | 1.0142 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.555778 | 0.606930 | 1.0920 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.161386 | 0.277485 | 1.7194 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.207983 | 0.363898 | 1.7497 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | avx2 | avx2 | gauss5x5:ring=avx2;align=32;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.210772 | 0.424872 | 2.0158 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000165 | 0.000269 | 1.6346 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000086 | 0.000143 | 1.6545 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.002239 | 0.002208 | 0.9864 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000307 | 0.001076 | 3.5049 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000293 | 0.000735 | 2.5074 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.420637 | 2.204602 | 5.2411 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.027967 | 0.324491 | 11.6028 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.028782 | 0.328625 | 11.4177 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.186015 | 0.981902 | 5.2786 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000050 | 0.000086 | 1.7246 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000011 | 2.2632 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000118 | 0.000086 | 0.7249 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.482333 | 0.028065 | 0.0582 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000046 | 0.000095 | 2.0703 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000006 | 0.000016 | 2.8377 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.476510 | 0.232865 | 0.4887 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.849454 | 0.496526 | 0.5845 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.124550 | 0.071559 | 0.5745 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.127536 | 0.072211 | 0.5662 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.379855 | 0.219127 | 0.5769 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.376191 | 0.219013 | 0.5822 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.503114 | 0.293723 | 0.5838 |  |
| MATCH_TEMPLATE | METHOD_0 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.421385 | 1.629771 | 1.1466 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.467230 | 1.729321 | 1.1786 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.293535 | 1.545379 | 1.1947 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | correlation_four_columns | avx2 | avx2 | template:dot4=avx2;tail=scalar | CV_8U | 1 | continuous | 320x240/16x16 | 1.436952 | 1.867401 | 1.2996 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.414918 | 0.391277 | 0.9430 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.008474 | 0.067446 | 7.9587 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.213101 | 0.315105 | 1.4787 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.598752 | 0.248317 | 0.4147 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 4.785564 | 5.964169 | 1.2463 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.633839 | 0.920192 | 1.4518 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 0.928566 | 0.893064 | 0.9618 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 2.291917 | 2.675678 | 1.1674 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 1080x1920 | 5.265429 | 6.518466 | 1.2380 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 479x641 | 0.732346 | 0.966264 | 1.3194 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.979217 | 0.963052 | 0.9835 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | avx2 | avx2 | remap:xy=vector;sample=fixed;tail=scalar | CV_8U | 3 | continuous | 720x1280 | 2.470466 | 2.933376 | 1.1874 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.198346 | 0.119936 | 0.6047 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.717056 | 0.360709 | 0.5030 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.829653 | 0.262888 | 0.3169 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.894350 | 0.262566 | 0.2936 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.487029 | 0.352010 | 0.7228 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.069187 | 0.041458 | 0.5992 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.070168 | 0.040543 | 0.5778 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.230760 | 0.185472 | 0.8037 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.166818 | 0.108665 | 0.6514 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.167258 | 0.111916 | 0.6691 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.565634 | 0.077498 | 0.1370 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.729462 | 0.606920 | 0.8320 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.104042 | 0.087379 | 0.8398 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.102998 | 0.085779 | 0.8328 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.304300 | 0.256721 | 0.8436 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.175261 | 0.101385 | 0.5785 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.635605 | 0.344225 | 0.5416 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.845140 | 0.461692 | 0.5463 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.306438 | 0.250299 | 0.8168 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.308858 | 0.261728 | 0.8474 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.407900 | 0.362499 | 0.8887 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 3.755644 | 0.652708 | 0.1738 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.565078 | 0.083232 | 0.1473 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.562527 | 0.076714 | 0.1364 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 1.679182 | 0.301213 | 0.1794 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.322691 | 0.292017 | 0.2208 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.652168 | 0.400402 | 0.2423 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.240846 | 0.065108 | 0.2703 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.194521 | 0.254912 | 1.3105 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.159487 | 0.320983 | 2.0126 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.248618 | 0.247831 | 0.9968 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.137219 | 0.136673 | 0.9960 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.005990 | 0.007594 | 1.2677 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006052 | 0.007587 | 1.2535 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.023721 | 0.030148 | 1.2709 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.546948 | 0.487869 | 0.8920 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.877154 | 4.232583 | 4.8254 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.151136 | 0.642084 | 4.2484 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.150270 | 0.628138 | 4.1801 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.408408 | 1.889385 | 4.6262 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.970546 | 0.820035 | 0.4161 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 2.535394 | 1.158835 | 0.4571 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 2.801579 | 1.661915 | 0.5932 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.442958 | 0.923704 | 2.0853 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.513066 | 0.812997 | 1.5846 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 1080x1920 | 9.998256 | 11.151380 | 1.1153 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 479x641 | 1.454708 | 1.645685 | 1.1313 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 480x640 | 1.452347 | 1.616752 | 1.1132 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | avx2 | avx2 | perspective:xy4=avx2;sample=c3_table;edge=scalar | CV_8U | 3 | continuous | 720x1280 | 4.326383 | 4.885916 | 1.1293 | Projective U8 C3 sampling with exact bilinear table |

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
