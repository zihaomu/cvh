# cvh P8 follow-up forced scalar vs OpenCV on Linux Intel Xeon Platinum 8573C

[Review and limitations](../README.md) · [Raw CSV](scalar.csv) · [Metadata](scalar.meta.json)

Generated at (UTC): `2026-12-15 02:57:17Z`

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
- Host: `Linux x86_64`
- CPU: `INTEL(R) XEON(R) PLATINUM 8573C`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `a3b06a7f7653f031a34da06d030c711c2a45b244`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `scalar.csv`; metadata: `scalar.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.3129`; median: `0.4660`.
- CVH faster: `87`; OpenCV faster or equal: `282`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.2756 | 0.4511 | 45 | 138 |
| imgproc | 186 | 0.3545 | 0.5087 | 42 | 144 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~7.88x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~2.24x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~4.51x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~4.84x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | OpenCV `~1.34x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~32.18x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.42x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.31x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.18x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | scalar | unknown | 1 | 0.1188 | OpenCV `8.42x` |
| ADD | scalar | scalar | unknown | 16 | 0.5476 | OpenCV `1.83x` |
| BITWISE_AND | phase1_public_header | scalar | unknown | 1 | 0.0626 | OpenCV `15.97x` |
| BITWISE_NOT | phase1_public_header | scalar | unknown | 1 | 0.0297 | OpenCV `33.71x` |
| BITWISE_OR | phase1_public_header | scalar | unknown | 1 | 0.0833 | OpenCV `12.00x` |
| BITWISE_XOR | phase1_public_header | scalar | unknown | 1 | 0.0554 | OpenCV `18.05x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.8269 | OpenCV `1.21x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.9153 | OpenCV `1.09x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3124 | OpenCV `3.20x` |
| CONVERT_FP16 | phase1_public_header | scalar | unknown | 1 | 0.1141 | OpenCV `8.76x` |
| CONVERT_SCALE_ABS | phase1_public_header | scalar | unknown | 1 | 0.1955 | OpenCV `5.11x` |
| COPY_TO | phase1_public_header | scalar | unknown | 1 | 0.6645 | OpenCV `1.50x` |
| COUNT_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 0.0052 | OpenCV `192.64x` |
| DIVIDE | scalar | scalar | unknown | 16 | 0.1466 | OpenCV `6.82x` |
| EXP | phase1_public_header | scalar | unknown | 1 | 0.1588 | OpenCV `6.30x` |
| EXTRACT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0971 | OpenCV `10.30x` |
| FIND_NON_ZERO | phase1_public_header | scalar | unknown | 3 | 0.4088 | OpenCV `2.45x` |
| FLIP | phase1_public_header | scalar | unknown | 1 | 0.5418 | OpenCV `1.85x` |
| FLIP_ND | phase1_public_header | scalar | unknown | 1 | 1.3842 | CVH `1.38x` |
| GEMM | gemm_nn, gemm_nn_packed_b | scalar | unknown | 10 | 0.1269 | OpenCV `7.88x` |
| HAS_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 1.1014 | CVH `1.10x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0741 | CVH `1.07x` |
| INSERT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0879 | OpenCV `11.38x` |
| IN_RANGE | phase1_public_header | scalar | unknown | 1 | 0.1123 | OpenCV `8.91x` |
| LOG | phase1_public_header | scalar | unknown | 1 | 0.2226 | OpenCV `4.49x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9810 | OpenCV `1.02x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0310 | CVH `1.03x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0580 | CVH `1.06x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1222 | OpenCV `8.18x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.4834 | OpenCV `2.07x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.1467 | CVH `1.15x` |
| MAX | phase1_public_header | scalar | unknown | 1 | 0.9456 | OpenCV `1.06x` |
| MEAN | phase1_public_header | scalar | unknown | 1 | 0.0653 | OpenCV `15.32x` |
| MEAN_STD_DEV | phase1_public_header | scalar | unknown | 1 | 0.0217 | OpenCV `46.09x` |
| MIN | phase1_public_header | scalar | unknown | 1 | 0.9769 | OpenCV `1.02x` |
| MIN_MAX_IDX | phase1_public_header | scalar | unknown | 1 | 0.0340 | OpenCV `29.37x` |
| MIN_MAX_LOC | phase1_public_header | scalar | unknown | 1 | 0.0356 | OpenCV `28.10x` |
| MIX_CHANNELS | phase1_public_header | scalar | unknown | 1 | 0.0864 | OpenCV `11.58x` |
| MULTIPLY | scalar | scalar | unknown | 16 | 1.0078 | CVH `1.01x` |
| NORM | phase1_public_header | scalar | unknown | 6 | 0.0238 | OpenCV `42.08x` |
| NORMALIZE | phase1_public_header | scalar | unknown | 4 | 0.0312 | OpenCV `32.01x` |
| PATCH_NANS | phase1_public_header | scalar | unknown | 1 | 1.2392 | CVH `1.24x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.8410 | OpenCV `1.19x` |
| POW | phase1_public_header | scalar | unknown | 1 | 0.1319 | OpenCV `7.58x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1720 | OpenCV `5.81x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3549 | OpenCV `2.82x` |
| REDUCE | phase1_public_header | scalar | unknown | 10 | 0.0378 | OpenCV `26.43x` |
| REDUCE_ARG_MAX | phase1_public_header | scalar | unknown | 1 | 0.2693 | OpenCV `3.71x` |
| REDUCE_ARG_MIN | phase1_public_header | scalar | unknown | 1 | 0.2145 | OpenCV `4.66x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 1.1481 | CVH `1.15x` |
| ROTATE | phase1_public_header | scalar | unknown | 1 | 0.4511 | OpenCV `2.22x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 1.0373 | CVH `1.04x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.2609 | OpenCV `3.83x` |
| SUBTRACT | scalar | scalar | unknown | 16 | 0.5507 | OpenCV `1.82x` |
| SUM | phase1_public_header | scalar | unknown | 1 | 0.0658 | OpenCV `15.20x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 4.3719 | CVH `4.37x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 1.8542 | CVH `1.85x` |
| TRANSPOSE | scalar | scalar | unknown | 16 | 0.3206 | OpenCV `3.12x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0118 | CVH `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0449 | OpenCV `22.28x` |
| ACCUMULATE_PRODUCT | phase1_public_header | public_header_baseline | unknown | 1 | 0.0509 | OpenCV `19.66x` |
| ACCUMULATE_SQUARE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0419 | OpenCV `23.85x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | public_header_baseline | unknown | 1 | 0.0711 | OpenCV `14.06x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | scalar | unknown | 1 | 0.2543 | OpenCV `3.93x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0406 | OpenCV `24.65x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.0772 | CVH `1.08x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.7423 | OpenCV `1.35x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.1641 | OpenCV `6.09x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.2965 | OpenCV `3.37x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 4.1039 | CVH `4.10x` |
| BOX_FILTER | box3x3 | scalar | unknown | 10 | 0.7079 | OpenCV `1.41x` |
| BUILD_PYRAMID | phase1_public_header | scalar | unknown | 1 | 0.1789 | OpenCV `5.59x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4882 | OpenCV `2.05x` |
| CANNY | canny_ring_nms | scalar | unknown | 4 | 0.5481 | OpenCV `1.82x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.6204 | OpenCV `1.61x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4278 | OpenCV `2.34x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.9334 | OpenCV `1.07x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.6910 | CVH `1.69x` |
| CONVERT_MAPS | phase1_public_header | public_header_baseline | unknown | 1 | 0.0069 | OpenCV `144.57x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.8025 | OpenCV `1.25x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.8437 | OpenCV `1.19x` |
| CREATE_HANNING_WINDOW | phase1_public_header | scalar | unknown | 1 | 5.4430 | CVH `5.44x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | scalar | unknown | 17 | 0.1860 | OpenCV `5.38x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2211 | OpenCV `4.52x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0691 | OpenCV `14.47x` |
| DILATE | morph_rect3x3 | scalar | unknown | 6 | 0.0204 | OpenCV `49.07x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.9282 | OpenCV `1.08x` |
| ERODE | morph_rect3x3 | scalar | unknown | 6 | 0.0202 | OpenCV `49.54x` |
| FILTER2D | cross3_direct | scalar | unknown | 10 | 0.3947 | OpenCV `2.53x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.3704 | OpenCV `2.70x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | scalar | unknown | 10 | 1.2657 | CVH `1.27x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.5599 | CVH `1.56x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 1.5817 | CVH `1.58x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 1.0237 | CVH `1.02x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.2672 | CVH `3.27x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.5014 | CVH `2.50x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 8.8598 | CVH `8.86x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.5094 | CVH `1.51x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 2.2618 | CVH `2.26x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7606 | OpenCV `1.31x` |
| INTEGRAL | phase1_public_header | public_header_baseline | unknown | 1 | 0.0537 | OpenCV `18.63x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.3823 | CVH `2.38x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.9483 | CVH `2.95x` |
| LAPLACIAN | derivative3_direct | scalar | unknown | 1 | 0.0255 | OpenCV `39.21x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.6439 | OpenCV `1.55x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.1430 | OpenCV `6.99x` |
| MEDIAN_BLUR | median_u8_c1_histogram | scalar | unknown | 1 | 0.0341 | OpenCV `29.36x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 7.5960 | CVH `7.60x` |
| PYR_DOWN | phase1_public_header | scalar | unknown | 1 | 0.3598 | OpenCV `2.78x` |
| PYR_UP | phase1_public_header | scalar | unknown | 1 | 0.1374 | OpenCV `7.28x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.8085 | OpenCV `1.24x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | scalar | unknown | 10 | 0.1323 | OpenCV `7.56x` |
| SCHARR | derivative3_direct | scalar | unknown | 1 | 0.0086 | OpenCV `116.23x` |
| SEP_FILTER2D | binomial3_typed | scalar | unknown | 10 | 0.2873 | OpenCV `3.48x` |
| SOBEL | derivative_convolve | scalar | unknown | 6 | 0.1423 | OpenCV `7.03x` |
| SPATIAL_GRADIENT | spatial_gradient3 | scalar | unknown | 1 | 0.0320 | OpenCV `31.30x` |
| SQR_BOX_FILTER | phase1_public_header | scalar | unknown | 1 | 1.6503 | CVH `1.65x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.9481 | CVH `1.95x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.1051 | OpenCV `9.52x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.5395 | OpenCV `1.85x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.7780 | CVH `1.78x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.2962 | OpenCV `3.38x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.685283 | 0.081427 | 0.1188 | phase1_representative_case |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.863961 | 0.868897 | 1.0057 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.120437 | 0.127984 | 1.0627 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.129648 | 0.127253 | 0.9815 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.363817 | 0.387011 | 1.0637 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.587969 | 2.674685 | 1.0335 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.381857 | 0.372029 | 0.9743 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.359207 | 0.358184 | 0.9972 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.102167 | 1.131628 | 1.0267 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.487145 | 0.219968 | 0.4515 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.077505 | 0.008837 | 0.1140 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.074522 | 0.008754 | 0.1175 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.194851 | 0.074088 | 0.3802 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.499583 | 0.629670 | 0.4199 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.229941 | 0.074337 | 0.3233 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.199765 | 0.080364 | 0.4023 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.645086 | 0.291523 | 0.4519 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.292663 | 0.080928 | 0.0626 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.947048 | 0.028094 | 0.0297 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.963482 | 0.080295 | 0.0833 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.442153 | 0.079917 | 0.0554 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.011196 | 0.009258 | 0.8269 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006887 | 0.006304 | 0.9153 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.598255 | 0.186874 | 0.3124 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.313152 | 0.035745 | 0.1141 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.772052 | 0.150952 | 0.1955 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.373329 | 0.248069 | 0.6645 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.689159 | 0.003577 | 0.0052 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.880117 | 0.863482 | 0.9811 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.119417 | 0.120140 | 1.0061 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.118042 | 0.128123 | 1.0854 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.359996 | 0.357710 | 0.9936 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.609650 | 2.593692 | 0.9939 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.367297 | 0.400355 | 1.0900 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.395921 | 0.398516 | 1.0066 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.152967 | 1.147501 | 0.9953 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 23.513720 | 0.494982 | 0.0211 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 3.550126 | 0.074937 | 0.0211 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.363292 | 0.073211 | 0.0218 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 10.512319 | 0.222785 | 0.0212 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 70.948966 | 1.529781 | 0.0216 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 10.498385 | 0.202251 | 0.0193 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 10.425994 | 0.229806 | 0.0220 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 31.394423 | 0.656901 | 0.0209 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.897678 | 0.142571 | 0.1588 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.828213 | 0.080443 | 0.0971 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.629768 | 0.213114 | 0.3384 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.238860 | 0.788816 | 0.6367 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.643555 | 0.204117 | 0.3172 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.332089 | 0.179941 | 0.5418 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.324007 | 0.448478 | 1.3842 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.793754 | 0.212074 | 0.1182 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 18.957499 | 2.196405 | 0.1159 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 0.994847 | 0.177577 | 0.1785 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 1.028567 | 0.113262 | 0.1101 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 134.352393 | 17.061941 | 0.1270 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.721231 | 0.187811 | 0.1091 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 18.787496 | 2.018832 | 0.1075 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 0.947275 | 0.227836 | 0.2405 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 1.081786 | 0.095793 | 0.0886 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 134.652375 | 17.051825 | 0.1266 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.000029 | 0.000031 | 1.1014 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.009362 | 0.010055 | 1.0741 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.794780 | 0.069849 | 0.0879 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | scalar | unknown | inrange:bounds=scalar;load=scalar;channel_reduce=scalar | CV_8U | 3 | continuous | 480x640 | 2.704746 | 0.303720 | 0.1123 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.912390 | 0.203072 | 0.2226 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.142472 | 0.136665 | 0.9592 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007682 | 0.007563 | 0.9845 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006527 | 0.006468 | 0.9909 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.039348 | 0.038949 | 0.9899 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.363221 | 0.373282 | 1.0277 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.032144 | 0.033710 | 1.0487 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.032937 | 0.032983 | 1.0014 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.157441 | 0.164809 | 1.0468 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.143638 | 0.150788 | 1.0498 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007397 | 0.007437 | 1.0054 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006346 | 0.007542 | 1.1885 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.028563 | 0.028531 | 0.9989 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000016 | 0.000002 | 0.1145 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000018 | 0.000002 | 0.1135 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000014 | 0.000002 | 0.1251 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000017 | 0.000002 | 0.1373 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000055 | 0.000027 | 0.4999 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000054 | 0.000026 | 0.4758 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000055 | 0.000026 | 0.4665 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000054 | 0.000026 | 0.4920 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.055197 | 0.065414 | 1.1851 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.008991 | 0.009185 | 1.0215 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.007481 | 0.008928 | 1.1934 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.020500 | 0.024530 | 1.1966 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.080760 | 0.076364 | 0.9456 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.283907 | 0.214304 | 0.0653 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | scalar | unknown | mean_stddev:load=scalar;accumulate=welford_long_double | CV_32F | 3 | continuous | 480x640 | 6.881650 | 0.149319 | 0.0217 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.081377 | 0.079494 | 0.9769 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.902931 | 0.030744 | 0.0340 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.909892 | 0.032380 | 0.0356 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.448959 | 0.211562 | 0.0864 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.841808 | 0.852514 | 1.0127 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.126945 | 0.117736 | 0.9275 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.122568 | 0.124001 | 1.0117 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.389191 | 0.391236 | 1.0053 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.652200 | 2.652479 | 1.0001 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.392056 | 0.377486 | 0.9628 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.366392 | 0.375018 | 1.0235 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.158059 | 1.177220 | 1.0165 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.190162 | 0.202874 | 1.0668 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.025639 | 0.025836 | 1.0077 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.025741 | 0.025884 | 1.0056 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.076297 | 0.083931 | 1.1001 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.661082 | 0.642036 | 0.9712 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.079962 | 0.082272 | 1.0289 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.081319 | 0.076276 | 0.9380 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.273884 | 0.290574 | 1.0609 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.273105 | 0.050225 | 0.0394 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.964352 | 0.013211 | 0.0137 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.517323 | 0.056231 | 0.0371 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.697890 | 0.028709 | 0.0169 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.591706 | 0.054608 | 0.0343 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.715330 | 0.026583 | 0.0155 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 2.500334 | 0.077423 | 0.0310 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 3.196670 | 0.084021 | 0.0263 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 3.070682 | 0.089162 | 0.0290 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 2.353233 | 0.094889 | 0.0403 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.023293 | 0.028864 | 1.2392 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.082397 | 0.069299 | 0.8410 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 3.342566 | 0.441016 | 0.1319 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 3.827516 | 0.704936 | 0.1842 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 4.537966 | 0.729237 | 0.1607 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.170135 | 0.041422 | 0.2435 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.511569 | 0.333226 | 0.2205 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.495515 | 0.412726 | 0.8329 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.184168 | 0.015044 | 0.0127 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.254925 | 0.019516 | 0.0156 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.437248 | 0.019436 | 0.0135 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.305558 | 0.019454 | 0.0149 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.177471 | 0.014939 | 0.0127 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.452059 | 0.013222 | 0.0091 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.624127 | 0.872823 | 0.5374 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.473278 | 0.884918 | 0.6006 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.793280 | 0.862137 | 0.4808 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.594581 | 0.013453 | 0.0084 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.093242 | 0.294364 | 0.2693 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.367029 | 0.293267 | 0.2145 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.008226 | 0.009444 | 1.1481 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | scalar | unknown | rotate90_cw:transpose=scalar;flip=scalar;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.796640 | 0.359348 | 0.4511 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.375266 | 0.389258 | 1.0373 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.305461 | 0.079700 | 0.2609 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.877672 | 0.850857 | 0.9694 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.128666 | 0.125354 | 0.9743 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.124090 | 0.129496 | 1.0436 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.370143 | 0.361906 | 0.9777 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.533205 | 2.583645 | 1.0199 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.371023 | 0.388484 | 1.0471 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.397420 | 0.370750 | 0.9329 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.156072 | 1.157224 | 1.0010 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.477702 | 0.203543 | 0.4261 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.067051 | 0.008831 | 0.1317 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.072216 | 0.009008 | 0.1247 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.201171 | 0.081570 | 0.4055 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.514609 | 0.619926 | 0.4093 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.196628 | 0.079335 | 0.4035 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.202971 | 0.077518 | 0.3819 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.696522 | 0.289720 | 0.4160 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.188021 | 0.209775 | 0.0658 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000002 | 0.000011 | 4.3719 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.071210 | 0.132040 | 1.8542 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 2.821095 | 1.290038 | 0.4573 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.337267 | 0.113092 | 0.3353 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.368192 | 0.139756 | 0.3796 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 1.269569 | 0.533647 | 0.4203 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.735681 | 3.675367 | 0.7761 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.667778 | 0.401371 | 0.6011 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.753124 | 0.391028 | 0.5192 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 2.224143 | 1.842238 | 0.8283 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 2.254916 | 0.290291 | 0.1287 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.325083 | 0.022788 | 0.0701 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.312572 | 0.020125 | 0.0644 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.985917 | 0.086367 | 0.0876 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 3.171555 | 1.610965 | 0.5079 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.428445 | 0.178430 | 0.4165 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.427097 | 0.194354 | 0.4551 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.363320 | 0.707170 | 0.5187 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.007234 | 0.007319 | 1.0118 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.661052 | 0.029672 | 0.0449 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.777778 | 0.039553 | 0.0509 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.673016 | 0.028222 | 0.0419 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.455846 | 0.032424 | 0.0711 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.455484 | 0.370170 | 0.2543 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 10.170010 | 0.412620 | 0.0406 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.452516 | 2.641876 | 1.0772 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.032933 | 0.024448 | 0.7423 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 4.974076 | 0.816269 | 0.1641 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 3.352550 | 0.993918 | 0.2965 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.002937 | 0.012055 | 4.1039 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.748395 | 0.349262 | 0.4667 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.123387 | 0.054906 | 0.4450 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.121213 | 0.051874 | 0.4280 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.313288 | 0.145280 | 0.4637 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.098846 | 0.150191 | 1.5194 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.302671 | 0.717094 | 2.3692 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.448416 | 1.061092 | 2.3663 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.347958 | 0.151400 | 0.4351 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.401187 | 0.150297 | 0.3746 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.462634 | 0.255541 | 0.5524 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.507961 | 0.090851 | 0.1789 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.055309 | 0.027004 | 0.4882 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 67.874391 | 38.305547 | 0.5644 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 10.167037 | 5.459650 | 0.5370 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 10.266338 | 5.495462 | 0.5353 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 30.464846 | 16.947590 | 0.5563 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000459 | 0.000265 | 0.5766 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000356 | 0.000296 | 0.8322 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000268 | 0.000156 | 0.5804 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000684 | 0.000364 | 0.5320 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.155526 | 0.066534 | 0.4278 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.352832 | 0.329338 | 0.9334 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.014677 | 0.024819 | 1.6910 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 2 | continuous | 480x640 | 32.463105 | 0.224536 | 0.0069 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.276482 | 0.221875 | 0.8025 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.160055 | 0.146318 | 0.9142 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.015744 | 0.010455 | 0.6640 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.015898 | 0.010437 | 0.6565 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.039693 | 0.034222 | 0.8622 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.075616 | 0.064231 | 0.8494 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.265344 | 0.263274 | 0.9922 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.368497 | 0.363328 | 0.9860 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.039647 | 0.035080 | 0.8848 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.076986 | 0.066031 | 0.8577 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.000821 | 0.004471 | 5.4430 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.396171 | 0.050143 | 0.1266 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.239023 | 0.175011 | 0.7322 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.024552 | 0.553339 | 0.5401 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.157073 | 0.093053 | 0.5924 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.151490 | 0.078539 | 0.5184 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.471677 | 0.253822 | 0.5381 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.170144 | 0.099573 | 0.5852 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.813937 | 0.125439 | 0.1541 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.274314 | 0.265177 | 0.9667 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.185362 | 0.036242 | 0.1955 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 2.827292 | 0.164011 | 0.0580 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.780351 | 0.652609 | 0.8363 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.412443 | 0.083044 | 0.2013 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 6.933216 | 0.104816 | 0.0151 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 4.052213 | 0.105194 | 0.0260 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 7.132318 | 0.165085 | 0.0231 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 3.839866 | 0.117154 | 0.0305 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.478273 | 0.105727 | 0.2211 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 2.158094 | 0.149168 | 0.0691 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 11.489586 | 0.220165 | 0.0192 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.671945 | 0.040600 | 0.0243 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.724068 | 0.031816 | 0.0185 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 4.986384 | 0.084248 | 0.0169 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.838146 | 0.079801 | 0.0208 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 4.869542 | 0.115591 | 0.0237 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.199703 | 0.185368 | 0.9282 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 11.385829 | 0.206431 | 0.0181 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.675271 | 0.040781 | 0.0243 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.615634 | 0.029896 | 0.0185 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 5.117495 | 0.080188 | 0.0157 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.784114 | 0.082819 | 0.0219 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 4.786370 | 0.115645 | 0.0242 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 2.667541 | 0.934621 | 0.3504 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.363093 | 0.141926 | 0.3909 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.356593 | 0.129688 | 0.3637 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.183334 | 0.435476 | 0.3680 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.233341 | 0.092978 | 0.3985 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.658848 | 0.363263 | 0.5514 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.899710 | 0.480897 | 0.5345 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.211898 | 0.413086 | 0.3409 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 1.192718 | 0.419485 | 0.3517 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.622592 | 0.577082 | 0.3557 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.238106 | 0.088201 | 0.3704 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.554119 | 0.893390 | 1.6123 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.111193 | 0.141536 | 1.2729 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.101228 | 0.120116 | 1.1866 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.264951 | 0.354713 | 1.3388 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.148418 | 0.143277 | 0.9654 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.462316 | 0.518614 | 1.1218 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.648815 | 0.768704 | 1.1848 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.274599 | 0.337252 | 1.2282 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.319747 | 0.480116 | 1.5015 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.378205 | 0.517327 | 1.3678 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000217 | 0.000339 | 1.5599 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000115 | 0.000182 | 1.5817 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.002909 | 0.002978 | 1.0237 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000418 | 0.001367 | 3.2672 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000386 | 0.000966 | 2.5014 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.427131 | 2.775974 | 6.4991 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.032639 | 0.413316 | 12.6635 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.034598 | 0.422639 | 12.2157 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.190619 | 1.168275 | 6.1288 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000072 | 0.000109 | 1.5094 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000006 | 0.000013 | 2.2618 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000164 | 0.000125 | 0.7606 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.765294 | 0.041078 | 0.0537 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000053 | 0.000125 | 2.3823 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000008 | 0.000022 | 2.9483 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 12.916110 | 0.329398 | 0.0255 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 1.020519 | 0.641411 | 0.6285 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.161877 | 0.098674 | 0.6096 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.156416 | 0.098590 | 0.6303 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.467617 | 0.290010 | 0.6202 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.444791 | 0.312019 | 0.7015 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.612871 | 0.415631 | 0.6782 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 15.103172 | 2.007627 | 0.1329 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 14.939699 | 2.259552 | 0.1512 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 14.732632 | 1.929596 | 0.1310 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 14.873152 | 2.360702 | 0.1587 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median_u8_c1_histogram | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 14.965482 | 0.509669 | 0.0341 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.011014 | 0.083660 | 7.5960 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.116365 | 0.401713 | 0.3598 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.344996 | 0.322242 | 0.1374 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 5.604502 | 7.523533 | 1.3424 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.687575 | 1.148195 | 1.6699 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.118338 | 1.135175 | 1.0151 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.663609 | 3.413210 | 1.2814 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 15.788166 | 8.202597 | 0.5195 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 2.308542 | 1.190538 | 0.5157 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.595080 | 1.209208 | 0.4660 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 7.130701 | 3.576698 | 0.5016 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.252378 | 0.151971 | 0.6022 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.816382 | 0.440116 | 0.5391 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 1.033589 | 0.313632 | 0.3034 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 1.109851 | 0.316460 | 0.2851 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 19.364117 | 0.363035 | 0.0187 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 2.915793 | 0.053494 | 0.0183 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 2.974547 | 0.050365 | 0.0169 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 8.788563 | 0.216082 | 0.0246 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.204024 | 0.138457 | 0.6786 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.216307 | 0.130615 | 0.6038 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 12.090094 | 0.104018 | 0.0086 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 3.385904 | 0.761463 | 0.2249 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.501239 | 0.098522 | 0.1966 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.517898 | 0.089835 | 0.1735 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.594646 | 0.329573 | 0.2067 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.183035 | 0.126016 | 0.6885 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.712300 | 0.429564 | 0.6031 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.953558 | 0.571740 | 0.5996 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.601217 | 0.340417 | 0.2126 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 1.606548 | 0.342731 | 0.2133 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.090633 | 0.448041 | 0.2143 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 6.347134 | 0.825434 | 0.1300 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.903779 | 0.104209 | 0.1153 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.014170 | 0.089826 | 0.0886 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.116810 | 0.363869 | 0.1167 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.740594 | 0.372618 | 0.2141 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.113532 | 0.528672 | 0.2501 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 2.632481 | 0.084108 | 0.0319 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.205500 | 0.339135 | 1.6503 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.201141 | 0.391842 | 1.9481 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 4.370398 | 0.255460 | 0.0585 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.698894 | 0.130405 | 0.1866 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.113356 | 0.011825 | 0.1043 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.105102 | 0.011374 | 0.1082 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.341472 | 0.035523 | 0.1040 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.130677 | 0.609984 | 0.5395 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.080784 | 5.500828 | 5.0897 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.187891 | 0.812576 | 4.3247 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.194834 | 0.823727 | 4.2278 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.516527 | 2.508189 | 4.8559 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 2.715526 | 1.109772 | 0.4087 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.257550 | 1.544347 | 0.4741 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 3.533198 | 2.147961 | 0.6079 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.542438 | 1.141656 | 2.1047 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.639013 | 1.012979 | 1.5852 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 45.116931 | 13.565750 | 0.3007 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 6.671409 | 2.029590 | 0.3042 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 6.840673 | 1.968648 | 0.2878 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 20.237851 | 5.920322 | 0.2925 | Shared fixed coordinate block and U8 bilinear sampling path |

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
