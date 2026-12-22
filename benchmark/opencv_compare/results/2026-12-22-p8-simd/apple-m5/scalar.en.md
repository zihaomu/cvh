# cvh vs OpenCV Benchmark Report (full)

Generated at (UTC): `2026-12-22 03:32:10Z`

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
- CVH commit: `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `scalar.csv`; metadata: `scalar.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.3373`; median: `0.5054`.
- CVH faster: `81`; OpenCV faster or equal: `288`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.2817 | 0.5050 | 39 | 144 |
| imgproc | 186 | 0.4027 | 0.5071 | 42 | 144 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~137.10x` | OpenCV WITH_LAPACK=ON. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~2.29x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~3.74x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~8.72x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.19x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~21.69x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~1.51x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | OpenCV `~1.05x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.60x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | scalar | unknown | 1 | 0.0453 | OpenCV `22.10x` |
| ADD | scalar | scalar | unknown | 16 | 0.7077 | OpenCV `1.41x` |
| BITWISE_AND | phase1_public_header | scalar | unknown | 1 | 0.0747 | OpenCV `13.38x` |
| BITWISE_NOT | phase1_public_header | scalar | unknown | 1 | 0.0508 | OpenCV `19.70x` |
| BITWISE_OR | phase1_public_header | scalar | unknown | 1 | 0.0775 | OpenCV `12.91x` |
| BITWISE_XOR | phase1_public_header | scalar | unknown | 1 | 0.0763 | OpenCV `13.11x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.9693 | OpenCV `1.03x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7504 | OpenCV `1.33x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.5363 | OpenCV `1.86x` |
| CONVERT_FP16 | phase1_public_header | scalar | unknown | 1 | 0.2506 | OpenCV `3.99x` |
| CONVERT_SCALE_ABS | phase1_public_header | scalar | unknown | 1 | 0.1511 | OpenCV `6.62x` |
| COPY_TO | phase1_public_header | scalar | unknown | 1 | 0.0500 | OpenCV `20.00x` |
| COUNT_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 0.0298 | OpenCV `33.52x` |
| DIVIDE | scalar | scalar | unknown | 16 | 0.7943 | OpenCV `1.26x` |
| EXP | phase1_public_header | scalar | unknown | 1 | 0.2267 | OpenCV `4.41x` |
| EXTRACT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0723 | OpenCV `13.84x` |
| FIND_NON_ZERO | phase1_public_header | scalar | unknown | 3 | 0.1917 | OpenCV `5.22x` |
| FLIP | phase1_public_header | scalar | unknown | 1 | 0.0377 | OpenCV `26.56x` |
| FLIP_ND | phase1_public_header | scalar | unknown | 1 | 0.3030 | OpenCV `3.30x` |
| GEMM | gemm_nn, gemm_nn_packed_b | scalar | unknown | 10 | 0.0073 | OpenCV `137.10x` |
| HAS_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 1.4881 | CVH `1.49x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.8114 | CVH `1.81x` |
| INSERT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.0672 | OpenCV `14.88x` |
| IN_RANGE | phase1_public_header | scalar | unknown | 1 | 0.0764 | OpenCV `13.09x` |
| LOG | phase1_public_header | scalar | unknown | 1 | 0.2930 | OpenCV `3.41x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0093 | CVH `1.01x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0715 | CVH `1.07x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9947 | OpenCV `1.01x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1406 | OpenCV `7.11x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.5645 | OpenCV `1.77x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9538 | OpenCV `1.05x` |
| MAX | phase1_public_header | scalar | unknown | 1 | 1.0155 | CVH `1.02x` |
| MEAN | phase1_public_header | scalar | unknown | 1 | 0.2187 | OpenCV `4.57x` |
| MEAN_STD_DEV | phase1_public_header | scalar | unknown | 1 | 0.1218 | OpenCV `8.21x` |
| MIN | phase1_public_header | scalar | unknown | 1 | 1.0194 | CVH `1.02x` |
| MIN_MAX_IDX | phase1_public_header | scalar | unknown | 1 | 0.0638 | OpenCV `15.67x` |
| MIN_MAX_LOC | phase1_public_header | scalar | unknown | 1 | 0.0560 | OpenCV `17.87x` |
| MIX_CHANNELS | phase1_public_header | scalar | unknown | 1 | 0.0673 | OpenCV `14.85x` |
| MULTIPLY | scalar | scalar | unknown | 16 | 0.7089 | OpenCV `1.41x` |
| NORM | phase1_public_header | scalar | unknown | 6 | 0.0463 | OpenCV `21.59x` |
| NORMALIZE | phase1_public_header | scalar | unknown | 4 | 0.0420 | OpenCV `23.82x` |
| PATCH_NANS | phase1_public_header | scalar | unknown | 1 | 0.3647 | OpenCV `2.74x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9986 | OpenCV `1.00x` |
| POW | phase1_public_header | scalar | unknown | 1 | 0.2197 | OpenCV `4.55x` |
| RANDN | normal_distribution | header_fastpath | unknown | 2 | 0.3944 | OpenCV `2.54x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.4998 | OpenCV `2.00x` |
| REDUCE | phase1_public_header | scalar | unknown | 10 | 0.0417 | OpenCV `23.97x` |
| REDUCE_ARG_MAX | phase1_public_header | scalar | unknown | 1 | 0.1631 | OpenCV `6.13x` |
| REDUCE_ARG_MIN | phase1_public_header | scalar | unknown | 1 | 0.1650 | OpenCV `6.06x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9465 | OpenCV `1.06x` |
| ROTATE | phase1_public_header | scalar | unknown | 1 | 0.1503 | OpenCV `6.65x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.7891 | OpenCV `1.27x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9713 | OpenCV `1.03x` |
| SUBTRACT | scalar | scalar | unknown | 16 | 0.7144 | OpenCV `1.40x` |
| SUM | phase1_public_header | scalar | unknown | 1 | 0.2104 | OpenCV `4.75x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 1.0820 | CVH `1.08x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 2.8708 | CVH `2.87x` |
| TRANSPOSE | transpose_interleaved_c3, transpose_tiled | scalar | unknown | 16 | 0.2623 | OpenCV `3.81x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0191 | CVH `1.02x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0633 | OpenCV `15.79x` |
| ACCUMULATE_PRODUCT | phase1_public_header | public_header_baseline | unknown | 1 | 0.0463 | OpenCV `21.61x` |
| ACCUMULATE_SQUARE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0695 | OpenCV `14.38x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | public_header_baseline | unknown | 1 | 0.0692 | OpenCV `14.44x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | scalar | unknown | 1 | 0.5054 | OpenCV `1.98x` |
| APPLY_COLOR_MAP | colormap_direct | scalar | unknown | 1 | 0.3263 | OpenCV `3.06x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.5548 | OpenCV `1.80x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8964 | OpenCV `1.12x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.4909 | OpenCV `2.04x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.4582 | OpenCV `2.18x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.5606 | CVH `2.56x` |
| BOX_FILTER | box3x3 | scalar | unknown | 10 | 0.5398 | OpenCV `1.85x` |
| BUILD_PYRAMID | phase1_public_header | scalar | unknown | 1 | 0.0678 | OpenCV `14.74x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.6460 | OpenCV `1.55x` |
| CANNY | canny_ring_nms | scalar | unknown | 4 | 3.4813 | CVH `3.48x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8433 | OpenCV `1.19x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4808 | OpenCV `2.08x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7174 | OpenCV `1.39x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9689 | OpenCV `1.03x` |
| CONVERT_MAPS | phase1_public_header | public_header_baseline | unknown | 1 | 0.0049 | OpenCV `202.39x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.5152 | OpenCV `1.94x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9543 | OpenCV `1.05x` |
| CREATE_HANNING_WINDOW | phase1_public_header | scalar | unknown | 1 | 2.5980 | CVH `2.60x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | scalar | unknown | 17 | 0.2862 | OpenCV `3.49x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | scalar | unknown | 1 | 0.1996 | OpenCV `5.01x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0882 | OpenCV `11.33x` |
| DILATE | morph_rect3x3 | scalar | unknown | 6 | 0.0274 | OpenCV `36.45x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.6727 | OpenCV `1.49x` |
| ERODE | morph_rect3x3 | scalar | unknown | 6 | 0.0279 | OpenCV `35.90x` |
| FILTER2D | cross3_direct | scalar | unknown | 10 | 0.4522 | OpenCV `2.21x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.8673 | OpenCV `1.15x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | scalar | unknown | 10 | 0.8148 | OpenCV `1.23x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.0623 | CVH `2.06x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.7600 | OpenCV `1.32x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9683 | OpenCV `1.03x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 4.5045 | CVH `4.50x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.5388 | CVH `2.54x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.3282 | CVH `11.33x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.9817 | OpenCV `1.02x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.1010 | CVH `1.10x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7276 | OpenCV `1.37x` |
| INTEGRAL | phase1_public_header | public_header_baseline | unknown | 1 | 0.4023 | OpenCV `2.49x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.6263 | CVH `1.63x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 3.3360 | CVH `3.34x` |
| LAPLACIAN | derivative3_direct | scalar | unknown | 1 | 0.0125 | OpenCV `80.28x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.2388 | OpenCV `4.19x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.0741 | OpenCV `13.49x` |
| MEDIAN_BLUR | median_u8_c1_histogram | scalar | unknown | 1 | 0.0297 | OpenCV `33.71x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.9981 | OpenCV `1.00x` |
| PYR_DOWN | phase1_public_header | scalar | unknown | 1 | 0.1139 | OpenCV `8.78x` |
| PYR_UP | phase1_public_header | scalar | unknown | 1 | 0.1954 | OpenCV `5.12x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 1.6436 | CVH `1.64x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | scalar | unknown | 10 | 0.1540 | OpenCV `6.49x` |
| SCHARR | derivative3_direct | scalar | unknown | 1 | 0.0119 | OpenCV `84.01x` |
| SEP_FILTER2D | binomial3_typed | scalar | unknown | 10 | 0.4559 | OpenCV `2.19x` |
| SOBEL | derivative_convolve | scalar | unknown | 6 | 0.4539 | OpenCV `2.20x` |
| SPATIAL_GRADIENT | spatial_gradient3 | scalar | unknown | 1 | 0.0637 | OpenCV `15.70x` |
| SQR_BOX_FILTER | phase1_public_header | scalar | unknown | 1 | 1.9928 | CVH `1.99x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.3109 | CVH `1.31x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.0249 | OpenCV `40.10x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9240 | OpenCV `1.08x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.8528 | CVH `1.85x` |
| WARP_PERSPECTIVE | projective_c3_table | scalar | unknown | 4 | 0.9091 | OpenCV `1.10x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.544288 | 0.024633 | 0.0453 | phase1_representative_case |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.224021 | 0.225671 | 1.0074 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.031675 | 0.032038 | 1.0114 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.032846 | 0.033212 | 1.0112 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.094917 | 0.097225 | 1.0243 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.652975 | 0.628817 | 0.9630 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.095513 | 0.095271 | 0.9975 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.095233 | 0.096750 | 1.0159 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.294083 | 0.288775 | 0.9819 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.108146 | 0.053979 | 0.4991 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.015813 | 0.007737 | 0.4893 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.014500 | 0.007037 | 0.4853 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.046933 | 0.023800 | 0.5071 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.329925 | 0.166625 | 0.5050 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.047633 | 0.023771 | 0.4990 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.044233 | 0.022492 | 0.5085 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.140683 | 0.071450 | 0.5079 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.318483 | 0.023796 | 0.0747 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.307887 | 0.015629 | 0.0508 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.308462 | 0.023896 | 0.0775 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.308658 | 0.023550 | 0.0763 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.005468 | 0.005300 | 0.9693 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004825 | 0.003621 | 0.7504 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.158483 | 0.084996 | 0.5363 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.072462 | 0.018163 | 0.2506 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.406308 | 0.061375 | 0.1511 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.444929 | 0.022250 | 0.0500 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.319679 | 0.009538 | 0.0298 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.222742 | 0.231746 | 1.0404 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.031946 | 0.031738 | 0.9935 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.032804 | 0.032875 | 1.0022 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.089567 | 0.094383 | 1.0538 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.654354 | 0.661396 | 1.0108 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.095446 | 0.095767 | 1.0034 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.095371 | 0.098721 | 1.0351 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.289117 | 0.304625 | 1.0536 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.932629 | 0.528537 | 0.5667 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.118125 | 0.071858 | 0.6083 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.110508 | 0.066712 | 0.6037 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.360708 | 0.215596 | 0.5977 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.492787 | 1.669529 | 0.6697 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.348508 | 0.223479 | 0.6412 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.339992 | 0.223604 | 0.6577 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.091971 | 0.646713 | 0.5922 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.346154 | 0.078467 | 0.2267 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.654646 | 0.047308 | 0.0723 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.578592 | 0.081550 | 0.1409 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.598621 | 0.212433 | 0.3549 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.578892 | 0.081571 | 0.1409 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.466413 | 0.017563 | 0.0377 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.462008 | 0.140004 | 0.3030 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.063350 | 0.003729 | 0.0035 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 10.024933 | 0.025333 | 0.0025 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 0.548954 | 0.005387 | 0.0098 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.691217 | 0.110887 | 0.1604 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 93.192375 | 0.166916 | 0.0018 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.061621 | 0.003529 | 0.0033 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 11.255937 | 0.020825 | 0.0019 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 0.547396 | 0.005075 | 0.0093 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.687558 | 0.108408 | 0.1577 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 92.965708 | 0.176459 | 0.0019 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000013 | 1.4881 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003667 | 0.006642 | 1.8114 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.716646 | 0.048171 | 0.0672 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | scalar | unknown | inrange:bounds=scalar;load=scalar;channel_reduce=scalar | CV_8U | 3 | continuous | 480x640 | 1.526583 | 0.116663 | 0.0764 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.445617 | 0.130554 | 0.2930 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.024942 | 0.024704 | 0.9905 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003817 | 0.003812 | 0.9989 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003721 | 0.003754 | 1.0090 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010246 | 0.010650 | 1.0394 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.078183 | 0.078262 | 1.0010 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.011504 | 0.013392 | 1.1641 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.010387 | 0.011879 | 1.1436 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.035617 | 0.035233 | 0.9892 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.024642 | 0.024246 | 0.9839 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003454 | 0.003425 | 0.9916 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003521 | 0.003438 | 0.9763 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010033 | 0.010312 | 1.0278 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000008 | 0.000001 | 0.1411 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000008 | 0.000001 | 0.1390 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000009 | 0.000001 | 0.1357 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000008 | 0.000001 | 0.1470 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000027 | 0.000015 | 0.5716 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000028 | 0.000015 | 0.5391 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000027 | 0.000015 | 0.5625 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000027 | 0.000016 | 0.5860 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.025504 | 0.024188 | 0.9484 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004342 | 0.003942 | 0.9078 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003958 | 0.004008 | 1.0126 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011508 | 0.010925 | 0.9493 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.023658 | 0.024025 | 1.0155 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.921204 | 0.201454 | 0.2187 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | scalar | unknown | mean_stddev:load=scalar;accumulate=welford_long_double | CV_32F | 3 | continuous | 480x640 | 1.229083 | 0.149671 | 0.1218 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.023563 | 0.024021 | 1.0194 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.557858 | 0.035600 | 0.0638 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.637725 | 0.035692 | 0.0560 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.082729 | 0.140208 | 0.0673 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.223042 | 0.231533 | 1.0381 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.032008 | 0.031688 | 0.9900 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.032829 | 0.033071 | 1.0074 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.091092 | 0.096858 | 1.0633 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.675871 | 0.663296 | 0.9814 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.095629 | 0.096308 | 1.0071 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.095383 | 0.098575 | 1.0335 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.289683 | 0.287883 | 0.9938 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.109479 | 0.055496 | 0.5069 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.015800 | 0.007629 | 0.4829 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.015508 | 0.007125 | 0.4594 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.046863 | 0.023767 | 0.5072 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.329500 | 0.167450 | 0.5082 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.047467 | 0.023754 | 0.5004 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.043588 | 0.022467 | 0.5154 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.141108 | 0.068750 | 0.4872 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.518929 | 0.019608 | 0.0378 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.537104 | 0.010312 | 0.0192 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.516829 | 0.029333 | 0.0568 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.461321 | 0.023904 | 0.0518 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.637854 | 0.037671 | 0.0591 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.461575 | 0.036133 | 0.0783 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 1.113092 | 0.031371 | 0.0282 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 1.152596 | 0.045008 | 0.0391 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 0.998833 | 0.057558 | 0.0576 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 1.154379 | 0.056529 | 0.0490 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.044808 | 0.016342 | 0.3647 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.031646 | 0.031600 | 0.9986 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.400746 | 0.307762 | 0.2197 | phase1_representative_case |
| RANDN | C3 | normal_distribution | header_fastpath | unknown | randn:normal;draw=u64 | CV_32F | 3 | continuous | 320x240 | 1.109163 | 0.445933 | 0.4020 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | normal_distribution | header_fastpath | unknown | randn:normal;draw=u64 | CV_8U | 3 | continuous | 320x240 | 1.176063 | 0.455104 | 0.3870 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.119567 | 0.027533 | 0.2303 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.345304 | 0.249504 | 0.7226 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.357967 | 0.268617 | 0.7504 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.731146 | 0.014658 | 0.0200 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.995037 | 0.018400 | 0.0185 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.993008 | 0.018404 | 0.0185 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.772583 | 0.018496 | 0.0239 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.722379 | 0.015538 | 0.0215 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.769950 | 0.026925 | 0.0350 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.001975 | 0.160033 | 0.1597 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.962367 | 0.160317 | 0.1666 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.742646 | 0.260313 | 0.3505 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.750354 | 0.010371 | 0.0138 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.919983 | 0.150058 | 0.1631 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.871246 | 0.143788 | 0.1650 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004983 | 0.004717 | 0.9465 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | scalar | unknown | rotate90_cw:transpose=scalar;flip=scalar;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.703392 | 0.105696 | 0.1503 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.116392 | 0.091842 | 0.7891 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.038071 | 0.036979 | 0.9713 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.223071 | 0.224083 | 1.0045 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.031792 | 0.032012 | 1.0069 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.032900 | 0.033179 | 1.0085 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.095321 | 0.096633 | 1.0138 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 0.645996 | 0.709192 | 1.0978 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.095537 | 0.096508 | 1.0102 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.094917 | 0.096558 | 1.0173 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.287258 | 0.289296 | 1.0071 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.101733 | 0.051667 | 0.5079 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.015817 | 0.007612 | 0.4813 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.014513 | 0.007025 | 0.4841 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.046867 | 0.023767 | 0.5071 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.330738 | 0.170379 | 0.5151 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.047438 | 0.023808 | 0.5019 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.044258 | 0.022162 | 0.5008 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.140912 | 0.071054 | 0.5042 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.957092 | 0.201371 | 0.2104 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0820 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.013450 | 0.038613 | 2.8708 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_32F | 1 | continuous | 1080x1920 | 1.489121 | 0.621358 | 0.4173 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_32F | 1 | continuous | 479x641 | 0.202608 | 0.033850 | 0.1671 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_32F | 1 | continuous | 480x640 | 0.208429 | 0.077338 | 0.3710 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_32F | 1 | continuous | 720x1280 | 0.609096 | 0.307925 | 0.5055 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_32F | 3 | continuous | 1080x1920 | 2.377988 | 1.566488 | 0.6587 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_32F | 3 | continuous | 479x641 | 0.277592 | 0.126008 | 0.4539 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_32F | 3 | continuous | 480x640 | 0.276083 | 0.161246 | 0.5840 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_32F | 3 | continuous | 720x1280 | 0.942242 | 0.608404 | 0.6457 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_8U | 1 | continuous | 1080x1920 | 1.401921 | 0.136937 | 0.0977 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_8U | 1 | continuous | 479x641 | 0.188558 | 0.010408 | 0.0552 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_8U | 1 | continuous | 480x640 | 0.182754 | 0.006767 | 0.0370 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_tiled | scalar | unknown | transpose:tiled | CV_8U | 1 | continuous | 720x1280 | 0.554612 | 0.028796 | 0.0519 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_8U | 3 | continuous | 1080x1920 | 1.839354 | 0.791025 | 0.4301 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_8U | 3 | continuous | 479x641 | 0.238600 | 0.088675 | 0.3716 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_8U | 3 | continuous | 480x640 | 0.245267 | 0.092975 | 0.3791 | correctness=upstream_pass |
| TRANSPOSE | continuous | transpose_interleaved_c3 | scalar | unknown | transpose:tiled | CV_8U | 3 | continuous | 720x1280 | 0.721958 | 0.390329 | 0.5407 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003925 | 0.004000 | 1.0191 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.297979 | 0.018867 | 0.0633 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.438525 | 0.020296 | 0.0463 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.263721 | 0.018337 | 0.0695 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.291592 | 0.020192 | 0.0692 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.437979 | 0.221354 | 0.5054 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | colormap_direct | scalar | unknown | colormap_direct | CV_8U | 1 | continuous | 480x640 | 0.703825 | 0.229675 | 0.3263 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.770573 | 0.982270 | 0.5548 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010391 | 0.009315 | 0.8964 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | bilateral:generic | CV_8U | 1 | continuous | 480x640 | 1.794438 | 0.880854 | 0.4909 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 0.481875 | 0.220787 | 0.4582 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001585 | 0.004058 | 2.5606 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.880875 | 0.295004 | 0.3349 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.137100 | 0.044617 | 0.3254 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.144529 | 0.044646 | 0.3089 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.411496 | 0.128325 | 0.3119 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.056600 | 0.099163 | 1.7520 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.152758 | 0.273304 | 1.7891 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.196967 | 0.383533 | 1.9472 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.399525 | 0.127312 | 0.3187 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.396371 | 0.127254 | 0.3210 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.532075 | 0.170571 | 0.3206 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.317067 | 0.021508 | 0.0678 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.023679 | 0.015296 | 0.6460 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 8.314171 | 29.492775 | 3.5473 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.216171 | 4.316137 | 3.5490 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.294204 | 4.481092 | 3.4624 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.766692 | 12.691800 | 3.3695 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000142 | 0.000147 | 1.0292 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000153 | 0.000123 | 0.8016 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000084 | 0.000057 | 0.6765 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000133 | 0.000120 | 0.9060 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.064912 | 0.031212 | 0.4808 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.183762 | 0.131833 | 0.7174 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.010424 | 0.010100 | 0.9689 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 2 | continuous | 480x640 | 12.743325 | 0.062963 | 0.0049 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.086392 | 0.044510 | 0.5152 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.046087 | 0.044825 | 0.9726 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.007279 | 0.006721 | 0.9233 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.007504 | 0.006954 | 0.9267 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.020867 | 0.020275 | 0.9716 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.027354 | 0.025450 | 0.9304 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.070529 | 0.076154 | 1.0798 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.100288 | 0.094571 | 0.9430 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.021413 | 0.019646 | 0.9175 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.028579 | 0.026687 | 0.9338 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.000467 | 0.001213 | 2.5980 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.262937 | 0.019292 | 0.0734 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.085725 | 0.041787 | 0.4875 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.260046 | 0.219125 | 0.8426 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.038554 | 0.032521 | 0.8435 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.039887 | 0.033717 | 0.8453 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.119567 | 0.101046 | 0.8451 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.039258 | 0.032525 | 0.8285 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.367658 | 0.056617 | 0.1540 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.146721 | 0.063642 | 0.4338 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.125233 | 0.015983 | 0.1276 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.294358 | 0.074963 | 0.2547 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.345037 | 0.060983 | 0.1767 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.172063 | 0.038400 | 0.2232 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.886683 | 0.070375 | 0.0794 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.409988 | 0.070708 | 0.1725 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.298058 | 0.056708 | 0.1903 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | yuv422packed:decode=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.402496 | 0.069371 | 0.1724 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | scalar | unknown | yuv420sp:two_plane=scalar | CV_8U | 1 | continuous | 480x640 | 0.382742 | 0.076379 | 0.1996 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.488096 | 0.043071 | 0.0882 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 5.744375 | 0.147367 | 0.0257 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.842533 | 0.023021 | 0.0273 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.842175 | 0.023125 | 0.0275 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 2.618000 | 0.066275 | 0.0253 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.179625 | 0.064871 | 0.0298 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.799800 | 0.082363 | 0.0294 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.136833 | 0.092046 | 0.6727 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 5.740613 | 0.142767 | 0.0249 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.823108 | 0.022804 | 0.0277 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.872196 | 0.023742 | 0.0272 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 2.612258 | 0.066675 | 0.0255 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.119746 | 0.067329 | 0.0318 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.814088 | 0.086467 | 0.0307 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.422300 | 0.630950 | 0.4436 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.207771 | 0.094200 | 0.4534 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.215246 | 0.094125 | 0.4373 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.639096 | 0.274942 | 0.4302 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.130121 | 0.068604 | 0.5272 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.358533 | 0.192238 | 0.5362 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.530946 | 0.221129 | 0.4165 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.636521 | 0.275092 | 0.4322 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.637996 | 0.274604 | 0.4304 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.849746 | 0.366675 | 0.4315 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.076904 | 0.066700 | 0.8673 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 1 | continuous | 1080x1920 | 0.282596 | 0.208892 | 0.7392 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 1 | continuous | 479x641 | 0.060562 | 0.030817 | 0.5088 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 1 | continuous | 480x640 | 0.061204 | 0.030812 | 0.5034 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 1 | continuous | 720x1280 | 0.138313 | 0.090800 | 0.6565 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.102083 | 0.111404 | 1.0913 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.264767 | 0.297596 | 1.1240 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.343479 | 0.406942 | 1.1848 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 3 | continuous | 480x640 | 0.154108 | 0.094771 | 0.6150 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 3 | roi | 479x641 | 0.182492 | 0.328342 | 1.7992 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | scalar | unknown | gauss5x5:ring=scalar | CV_8U | 4 | continuous | 480x640 | 0.197587 | 0.127450 | 0.6450 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000127 | 0.000262 | 2.0623 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000125 | 0.000095 | 0.7600 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.001065 | 0.001032 | 0.9683 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000230 | 0.001038 | 4.5045 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000268 | 0.000681 | 2.5388 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.085246 | 0.977533 | 11.4672 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.018346 | 0.154996 | 8.4486 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.012121 | 0.160312 | 13.2262 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.033962 | 0.436479 | 12.8518 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000068 | 0.000067 | 0.9817 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000004 | 0.000005 | 1.1010 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000102 | 0.000075 | 0.7276 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.109800 | 0.044175 | 0.4023 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000038 | 0.000062 | 1.6263 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000003 | 0.000008 | 3.3360 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 9.553671 | 0.119000 | 0.0125 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.809700 | 0.192842 | 0.2382 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.115358 | 0.027550 | 0.2388 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.119429 | 0.028579 | 0.2393 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.359683 | 0.085558 | 0.2379 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.344846 | 0.082492 | 0.2392 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.459892 | 0.110108 | 0.2394 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.590950 | 1.046042 | 0.0831 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.743837 | 1.047867 | 0.0822 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.496613 | 0.749162 | 0.0599 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 12.700171 | 0.936404 | 0.0737 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median_u8_c1_histogram | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 8.597067 | 0.255046 | 0.0297 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.033906 | 0.033843 | 0.9981 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.598650 | 0.068163 | 0.1139 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.863796 | 0.168746 | 0.1954 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 2.340937 | 5.949379 | 2.5415 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.320113 | 0.716729 | 2.2390 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 0.465733 | 0.728242 | 1.5636 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 1.209817 | 4.448713 | 3.6772 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 1080x1920 | 4.528392 | 5.341550 | 1.1796 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 479x641 | 0.597358 | 0.757971 | 1.2689 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 480x640 | 0.759242 | 0.748196 | 0.9855 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | remap:scalar | CV_8U | 3 | continuous | 720x1280 | 2.020308 | 2.229871 | 1.1037 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.099613 | 0.086179 | 0.8651 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.281167 | 0.257529 | 0.9159 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;interpolate=fixed8_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.518767 | 0.060112 | 0.1159 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;interpolate=fixed8_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 0.516437 | 0.060004 | 0.1162 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 2.787317 | 0.087279 | 0.0313 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.367462 | 0.013204 | 0.0359 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.427533 | 0.013462 | 0.0315 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.286979 | 0.041883 | 0.0325 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.123450 | 0.095312 | 0.7721 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.121029 | 0.095792 | 0.7915 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 9.616829 | 0.114479 | 0.0119 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.951588 | 0.647487 | 0.3318 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.286650 | 0.092542 | 0.3228 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.295704 | 0.103600 | 0.3503 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.880363 | 0.283763 | 0.3223 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.066492 | 0.077479 | 1.1652 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.304667 | 0.215163 | 0.7062 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.222504 | 0.264567 | 1.1890 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.854017 | 0.273321 | 0.3200 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.825479 | 0.273575 | 0.3314 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.181221 | 0.365308 | 0.3093 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.815508 | 0.856654 | 0.4719 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.261463 | 0.119467 | 0.4569 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.285371 | 0.124871 | 0.4376 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.886721 | 0.342238 | 0.3860 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.624950 | 0.321117 | 0.5138 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.907779 | 0.424133 | 0.4672 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.551792 | 0.035142 | 0.0637 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.091450 | 0.182242 | 1.9928 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.092054 | 0.120671 | 1.3109 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 2.305296 | 0.061246 | 0.0266 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 1.471621 | 0.033700 | 0.0229 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.169454 | 0.005213 | 0.0308 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.237808 | 0.005342 | 0.0225 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.689200 | 0.015821 | 0.0230 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.178079 | 0.164542 | 0.9240 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.489621 | 2.079742 | 4.2477 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.074762 | 0.306521 | 4.0999 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.077038 | 0.307887 | 3.9966 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.216033 | 0.924996 | 4.2817 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.963200 | 0.492146 | 0.5109 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 1.292325 | 0.782333 | 0.6054 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.485600 | 0.815508 | 0.5489 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.237812 | 0.801996 | 3.3724 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.342713 | 0.516829 | 1.5081 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 1080x1920 | 7.576987 | 6.698629 | 0.8841 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 479x641 | 1.107137 | 1.026992 | 0.9276 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 480x640 | 1.113804 | 1.053829 | 0.9462 | Projective U8 C3 sampling with exact bilinear table |
| WARP_PERSPECTIVE | projective_linear_u8c3 | projective_c3_table | scalar | unknown | perspective:xy=scalar;sample=c3_table | CV_8U | 3 | continuous | 720x1280 | 3.346404 | 2.945325 | 0.8801 | Projective U8 C3 sampling with exact bilinear table |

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
