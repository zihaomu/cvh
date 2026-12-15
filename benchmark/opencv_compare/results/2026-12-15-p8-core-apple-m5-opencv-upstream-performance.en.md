# cvh P8 follow-up Auto vs OpenCV on Apple M5

[Review and limitations](2026-12-15-p8-core/README.md) · [Raw CSV](2026-12-15-p8-core-apple-m5-opencv-upstream-performance.csv) · [Metadata](2026-12-15-p8-core-apple-m5-opencv-upstream-performance.meta.json)

Generated at (UTC): `2026-12-15 02:20:17Z`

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
- Host: `Darwin arm64`
- CPU: `Apple M5`
- Compiler: `Apple clang version 21.0.0 (clang-2100.0.123.102)`
- Build type: `Release`
- CVH commit: `a3b06a7f7653f031a34da06d030c711c2a45b244`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `2026-12-15-p8-core-apple-m5-opencv-upstream-performance.csv`; metadata: `2026-12-15-p8-core-apple-m5-opencv-upstream-performance.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.8665`; median: `0.8062`.
- CVH faster: `106`; OpenCV faster or equal: `263`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.7635 | 0.7798 | 34 | 149 |
| imgproc | 186 | 0.9814 | 0.9382 | 72 | 114 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~4.36x` | OpenCV WITH_LAPACK=ON. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | CVH `~1.24x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.35x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~2.91x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | CVH `~1.28x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.05x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~1.52x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | OpenCV `~1.06x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~1.36x` | Template matching uses UI correlation and squared-window integrals; histogram paths use typed scans and method-specialized double reductions | Keep histogram/template numeric and dispatch coverage stable, then continue with random fills |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.7782 | OpenCV `1.29x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.7770 | OpenCV `1.29x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 0.6995 | OpenCV `1.43x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.4830 | OpenCV `2.07x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 0.7071 | OpenCV `1.41x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.7126 | OpenCV `1.40x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.9674 | OpenCV `1.03x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.6032 | OpenCV `1.66x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.5841 | OpenCV `1.71x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.2245 | CVH `1.22x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.5926 | OpenCV `1.69x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 0.9926 | OpenCV `1.01x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| DIVIDE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.6895 | OpenCV `1.45x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.4812 | OpenCV `2.08x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.7929 | CVH `2.79x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 3.3131 | CVH `3.31x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 0.9958 | OpenCV `1.00x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 7.7694 | CVH `7.77x` |
| GEMM | gemm_nn, gemm_nn_packed_b | neon | neon | 10 | 0.2292 | OpenCV `4.36x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 1.4881 | CVH `1.49x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.8263 | CVH `1.83x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 3.0780 | CVH `3.08x` |
| IN_RANGE | phase1_public_header | neon | neon | 1 | 6.8792 | CVH `6.88x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.6201 | OpenCV `1.61x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0080 | CVH `1.01x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 1.0739 | CVH `1.07x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9994 | OpenCV `1.00x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1345 | OpenCV `7.43x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.4728 | OpenCV `2.12x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 0.9831 | OpenCV `1.02x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.6848 | OpenCV `1.46x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 1.9626 | CVH `1.96x` |
| MEAN_STD_DEV | phase1_public_header | neon | neon | 1 | 0.7895 | OpenCV `1.27x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.6810 | OpenCV `1.47x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.7120 | OpenCV `1.40x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.7054 | OpenCV `1.42x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 3.6415 | CVH `3.64x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.7839 | OpenCV `1.28x` |
| NORM | phase1_public_header | neon | neon | 6 | 0.6586 | OpenCV `1.52x` |
| NORMALIZE | phase1_public_header | neon, opencv_ui | neon, unknown | 4 | 0.7004 | OpenCV `1.43x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 0.8099 | OpenCV `1.23x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9922 | OpenCV `1.01x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.6160 | OpenCV `1.62x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.3837 | OpenCV `2.61x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.5016 | OpenCV `1.99x` |
| REDUCE | phase1_public_header | neon, opencv_ui | neon, unknown | 10 | 1.2186 | CVH `1.22x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 0.9980 | OpenCV `1.00x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.0059 | CVH `1.01x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9617 | OpenCV `1.04x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.3871 | OpenCV `2.58x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.8198 | OpenCV `1.22x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.9927 | OpenCV `1.01x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.7900 | OpenCV `1.27x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 1.9400 | CVH `1.94x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 1.0000 | OpenCV `1.00x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 2.8711 | CVH `2.87x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.6678 | OpenCV `1.50x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 0.9925 | OpenCV `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.3175 | OpenCV `3.15x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.3394 | OpenCV `2.95x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.3985 | OpenCV `2.51x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.3392 | OpenCV `2.95x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.6238 | OpenCV `1.60x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.3225 | OpenCV `3.10x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 0.5717 | OpenCV `1.75x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8822 | OpenCV `1.13x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.5207 | OpenCV `1.92x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.4304 | OpenCV `2.32x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.5211 | CVH `2.52x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 1.0970 | CVH `1.10x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 0.2900 | OpenCV `3.45x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.6427 | OpenCV `1.56x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 1.0591 | CVH `1.06x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.8394 | OpenCV `1.19x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.5036 | OpenCV `1.99x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7300 | OpenCV `1.37x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9888 | OpenCV `1.01x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.5907 | OpenCV `1.69x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.4981 | OpenCV `2.01x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.9672 | OpenCV `1.03x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 1.8473 | CVH `1.85x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | neon, opencv_ui, scalar | neon, unknown | 17 | 0.7392 | OpenCV `1.35x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.1945 | OpenCV `5.14x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0885 | OpenCV `11.30x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6514 | OpenCV `1.54x` |
| EQUALIZE_HIST | phase1_public_header | opencv_ui | unknown | 1 | 1.0506 | CVH `1.05x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.6590 | OpenCV `1.52x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 2.2017 | CVH `2.20x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.6280 | OpenCV `1.59x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 0.6807 | OpenCV `1.47x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.9757 | CVH `1.98x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.7391 | OpenCV `1.35x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 0.9797 | OpenCV `1.02x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 4.3525 | CVH `4.35x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.3968 | CVH `2.40x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 11.3807 | CVH `11.38x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 0.9478 | OpenCV `1.06x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.0917 | CVH `1.09x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.6892 | OpenCV `1.45x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.5611 | OpenCV `1.78x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.7021 | CVH `1.70x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 4.0096 | CVH `4.01x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.4402 | OpenCV `2.27x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.7734 | OpenCV `1.29x` |
| MATCH_TEMPLATE | opencv_ui | opencv_ui | unknown | 4 | 0.6670 | OpenCV `1.50x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.5910 | OpenCV `1.69x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.9971 | OpenCV `1.00x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.1923 | OpenCV `5.20x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.7272 | OpenCV `1.38x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 1.6046 | CVH `1.60x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | neon, opencv_ui, scalar | neon, unknown | 10 | 0.7723 | OpenCV `1.29x` |
| SCHARR | derivative3_direct | neon | neon | 1 | 1.2355 | CVH `1.24x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 1.6989 | CVH `1.70x` |
| SOBEL | derivative_convolve | neon | neon | 6 | 1.2854 | CVH `1.29x` |
| SPATIAL_GRADIENT | spatial_gradient3 | neon | neon | 1 | 0.6673 | OpenCV `1.50x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.3328 | CVH `1.33x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.3180 | CVH `1.32x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.9872 | OpenCV `1.01x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.9427 | OpenCV `1.06x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.8455 | CVH `1.85x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.4344 | OpenCV `2.30x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.029004 | 0.022571 | 0.7782 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.261000 | 0.203538 | 0.7798 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044504 | 0.033304 | 0.7483 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039787 | 0.029675 | 0.7458 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.122167 | 0.096875 | 0.7930 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.794508 | 0.624183 | 0.7856 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.126850 | 0.098625 | 0.7775 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.111363 | 0.089892 | 0.8072 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.334888 | 0.272187 | 0.8128 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.065608 | 0.053763 | 0.8194 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009658 | 0.007325 | 0.7584 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009454 | 0.007017 | 0.7422 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.030321 | 0.022062 | 0.7276 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.203288 | 0.160879 | 0.7914 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.029587 | 0.022358 | 0.7557 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.027071 | 0.022367 | 0.8262 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.086113 | 0.066292 | 0.7698 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.032367 | 0.022642 | 0.6995 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.030692 | 0.014825 | 0.4830 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031796 | 0.022483 | 0.7071 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031733 | 0.022613 | 0.7126 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.005827 | 0.005637 | 0.9674 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.004704 | 0.002838 | 0.6032 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.158079 | 0.092337 | 0.5841 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.014529 | 0.017792 | 1.2245 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.101513 | 0.060158 | 0.5926 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.024133 | 0.023954 | 0.9926 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.008671 | 0.008671 | 1.0000 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.280592 | 0.223121 | 0.7952 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044746 | 0.033104 | 0.7398 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039525 | 0.029604 | 0.7490 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.122646 | 0.098421 | 0.8025 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.794200 | 0.651792 | 0.8207 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.121967 | 0.095250 | 0.7810 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.112875 | 0.091563 | 0.8112 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.354387 | 0.297446 | 0.8393 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.823575 | 0.484988 | 0.5889 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.111875 | 0.068000 | 0.6078 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.110667 | 0.066729 | 0.6030 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.337525 | 0.202137 | 0.5989 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.533404 | 1.459171 | 0.5760 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.337604 | 0.200654 | 0.5943 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.333733 | 0.200804 | 0.6017 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.019592 | 0.647208 | 0.6348 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.151708 | 0.072996 | 0.4812 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.016313 | 0.045558 | 2.7929 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.008817 | 0.072938 | 8.2727 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.359262 | 0.192779 | 0.5366 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.008908 | 0.072983 | 8.1927 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017688 | 0.017612 | 0.9958 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.017671 | 0.137292 | 7.7694 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 128x128x128 | 0.035367 | 0.003463 | 0.0979 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 256x256x256 | 0.272262 | 0.022325 | 0.0820 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 256x32x256 | 0.034579 | 0.005217 | 0.1509 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 32x512x64 | 0.020846 | 0.116538 | 5.5905 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | neon | neon | neon | CV_32F | 1 | continuous | 512x512x512 | 2.165625 | 0.173833 | 0.0803 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 128x128x128 | 0.034004 | 0.003429 | 0.1008 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 256x256x256 | 0.266900 | 0.021579 | 0.0809 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 256x32x256 | 0.033917 | 0.005725 | 0.1688 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 32x512x64 | 0.017842 | 0.116546 | 6.5322 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | neon | neon | neon | CV_32F | 1 | continuous | 512x512x512 | 2.140583 | 0.175583 | 0.0820 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000013 | 1.4881 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003671 | 0.006704 | 1.8263 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.015121 | 0.046542 | 3.0780 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | neon | neon | inrange:bounds=scalar;type=u8c3;load=neon_deinterleave;compare=inclusive;reduce=channel_and;store=mask;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.015975 | 0.109896 | 6.8792 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.210454 | 0.130500 | 0.6201 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.024325 | 0.025000 | 1.0277 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003817 | 0.003683 | 0.9651 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003671 | 0.003687 | 1.0045 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010292 | 0.010663 | 1.0360 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.078621 | 0.078350 | 0.9966 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.010587 | 0.013404 | 1.2660 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.011488 | 0.011846 | 1.0312 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.034000 | 0.034758 | 1.0223 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.024525 | 0.023613 | 0.9628 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.003392 | 0.003396 | 1.0012 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003338 | 0.003383 | 1.0137 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.010038 | 0.010246 | 1.0208 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000009 | 0.000001 | 0.1307 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000008 | 0.000001 | 0.1380 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000008 | 0.000001 | 0.1380 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000009 | 0.000001 | 0.1316 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000032 | 0.000015 | 0.4722 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000033 | 0.000015 | 0.4653 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000032 | 0.000015 | 0.4762 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000031 | 0.000015 | 0.4776 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.025750 | 0.024221 | 0.9406 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004242 | 0.003796 | 0.8949 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.003887 | 0.004267 | 1.0975 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.011492 | 0.011617 | 1.0109 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.032583 | 0.022312 | 0.6848 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.097104 | 0.190579 | 1.9626 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | neon | neon | mean_stddev:pass=two;load=neon_deinterleave;accumulate=f64;tail=scalar | CV_32F | 3 | continuous | 480x640 | 0.163858 | 0.129358 | 0.7895 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.033108 | 0.022546 | 0.6810 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.045392 | 0.032317 | 0.7120 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.045038 | 0.031771 | 0.7054 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038538 | 0.140333 | 3.6415 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.280300 | 0.231167 | 0.8247 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044846 | 0.033008 | 0.7360 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.040050 | 0.029650 | 0.7403 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.122054 | 0.098325 | 0.8056 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.798950 | 0.651992 | 0.8161 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.121996 | 0.095229 | 0.7806 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.113075 | 0.091392 | 0.8082 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.353658 | 0.300233 | 0.8489 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.063908 | 0.051621 | 0.8077 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009708 | 0.007312 | 0.7532 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009325 | 0.007029 | 0.7538 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.030183 | 0.022350 | 0.7405 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.204854 | 0.154950 | 0.7564 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.027946 | 0.022363 | 0.8002 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.027400 | 0.022358 | 0.8160 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.087642 | 0.067187 | 0.7666 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.024096 | 0.020742 | 0.8608 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.019121 | 0.010250 | 0.5361 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.055458 | 0.028342 | 0.5110 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.040438 | 0.023900 | 0.5910 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | neon | neon | norm:input=diff;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.055321 | 0.036379 | 0.6576 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | neon | neon | norm:input=single;load=neon;accumulate=f32_block;merge=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.040571 | 0.036117 | 0.8902 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.048087 | 0.031154 | 0.6479 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069383 | 0.044913 | 0.6473 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | neon | neon | normalize:reduce=neon_f32_block_f64_merge;apply=neon_f64;unroll=4;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.069475 | 0.057379 | 0.8259 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.086446 | 0.060067 | 0.6948 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.020079 | 0.016262 | 0.8099 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.029967 | 0.029733 | 0.9922 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.468637 | 0.288683 | 0.6160 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.115750 | 0.424913 | 0.3808 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 1.175558 | 0.454358 | 0.3865 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.112617 | 0.026267 | 0.2332 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 0.345025 | 0.249613 | 0.7235 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.358442 | 0.268092 | 0.7479 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.013487 | 0.013508 | 1.0015 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.037225 | 0.017079 | 0.4588 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.038758 | 0.017321 | 0.4469 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.013617 | 0.017371 | 1.2757 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=0;load=neon;row_group=4;accumulate=f32_block;merge=f64;fallback=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.013596 | 0.013858 | 1.0193 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.018283 | 0.009538 | 0.5217 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.053400 | 0.151004 | 2.8278 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.053500 | 0.148400 | 2.7738 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.018821 | 0.242596 | 12.8898 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | neon | neon | reduce:axis=1;load=neon;accumulate=f64;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.018542 | 0.009504 | 0.5126 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.141954 | 0.141671 | 0.9980 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.142150 | 0.142983 | 1.0059 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005004 | 0.004812 | 0.9617 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.272379 | 0.105429 | 0.3871 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.107933 | 0.088479 | 0.8198 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.036608 | 0.036342 | 0.9927 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.254967 | 0.223317 | 0.8759 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.044892 | 0.033200 | 0.7396 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039487 | 0.031912 | 0.8082 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.122067 | 0.096946 | 0.7942 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 0.750158 | 0.668954 | 0.8918 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.122200 | 0.095175 | 0.7788 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.112563 | 0.089533 | 0.7954 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.328462 | 0.290300 | 0.8838 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.070567 | 0.051608 | 0.7313 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.009671 | 0.007325 | 0.7574 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.009321 | 0.007013 | 0.7523 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.029250 | 0.022033 | 0.7533 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.199117 | 0.160521 | 0.8062 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.029475 | 0.022342 | 0.7580 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.029133 | 0.022029 | 0.7562 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.084421 | 0.065979 | 0.7816 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.099925 | 0.193854 | 1.9400 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0000 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.012733 | 0.036558 | 2.8711 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.592367 | 0.571571 | 0.9649 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.035563 | 0.035162 | 0.9888 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.074629 | 0.070417 | 0.9436 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.308029 | 0.296525 | 0.9627 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 2.256171 | 1.569433 | 0.6956 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.296921 | 0.124229 | 0.4184 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.279329 | 0.149821 | 0.5364 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 0.921262 | 0.595996 | 0.6469 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.101217 | 0.126975 | 1.2545 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.010354 | 0.009800 | 0.9465 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.006796 | 0.006725 | 0.9896 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.050942 | 0.026562 | 0.5214 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.763300 | 0.750750 | 0.4258 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.241017 | 0.090600 | 0.3759 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.239367 | 0.083013 | 0.3468 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.747812 | 0.393154 | 0.5257 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.003854 | 0.003825 | 0.9925 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.059308 | 0.018829 | 0.3175 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.061392 | 0.020838 | 0.3394 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.047100 | 0.018771 | 0.3985 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.060829 | 0.020633 | 0.3392 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.340658 | 0.212517 | 0.6238 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.682163 | 0.219983 | 0.3225 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 1.768548 | 1.011135 | 0.5717 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.009803 | 0.008648 | 0.8822 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.782975 | 0.928412 | 0.5207 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 0.512529 | 0.220613 | 0.4304 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.001494 | 0.003766 | 2.5211 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.266771 | 0.264763 | 0.9925 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.041967 | 0.041404 | 0.9866 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.041042 | 0.043125 | 1.0508 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.118717 | 0.123350 | 1.0390 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.070083 | 0.102192 | 1.4581 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.199433 | 0.289017 | 1.4492 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.261354 | 0.383813 | 1.4686 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.127279 | 0.122617 | 0.9634 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.138858 | 0.114325 | 0.8233 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.163612 | 0.156913 | 0.9590 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.071433 | 0.020713 | 0.2900 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.024175 | 0.015538 | 0.6427 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 27.027342 | 28.473150 | 1.0535 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 3.850642 | 4.110575 | 1.0675 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 3.877562 | 4.129437 | 1.0650 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 11.856625 | 12.453750 | 1.0504 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000147 | 0.000151 | 1.0226 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000155 | 0.000123 | 0.7978 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000085 | 0.000058 | 0.6847 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000135 | 0.000120 | 0.8885 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.059425 | 0.029929 | 0.5036 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.172437 | 0.125887 | 0.7300 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.009676 | 0.009567 | 0.9888 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.109954 | 0.064950 | 0.5907 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.092269 | 0.045958 | 0.4981 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.041146 | 0.041067 | 0.9981 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.006800 | 0.006350 | 0.9338 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.007187 | 0.006454 | 0.8980 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.020217 | 0.019496 | 0.9643 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.027346 | 0.025525 | 0.9334 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.074196 | 0.081154 | 1.0938 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.099700 | 0.101813 | 1.0212 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.020692 | 0.019612 | 0.9478 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.026342 | 0.024463 | 0.9287 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.000654 | 0.001208 | 1.8473 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;alpha=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.025808 | 0.019333 | 0.7491 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.085758 | 0.041783 | 0.4872 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.219550 | 0.219454 | 0.9996 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.032542 | 0.031354 | 0.9635 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.032508 | 0.031300 | 0.9628 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.097629 | 0.097408 | 0.9977 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.030642 | 0.030633 | 0.9997 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.071133 | 0.053304 | 0.7494 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.142679 | 0.060958 | 0.4272 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;shuffle=neon;store=neon;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.016037 | 0.016033 | 0.9997 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_encode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.122079 | 0.070925 | 0.5810 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_encode:load=neon;luma=neon;chroma=neon;store=neon;tail=scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.077604 | 0.057392 | 0.7395 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | neon | neon | cvtcolor_packed:load=neon;gray=neon;store=neon;tail=scalar | CV_8U | 4 | continuous | 480x640 | 0.040029 | 0.038404 | 0.9594 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420p_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 0.116492 | 0.066196 | 0.5682 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv420sp_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 0.091579 | 0.065625 | 0.7166 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv444_decode:load=neon;convert=neon;store=neon;tail=scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 0.110537 | 0.053687 | 0.4857 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | neon | neon | cvtcolor_yuv422packed_decode:load=neon;chroma=neon;convert=neon;store=neon;tail=scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 0.096508 | 0.064354 | 0.6668 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.363425 | 0.070696 | 0.1945 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.485612 | 0.042963 | 0.0885 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.188208 | 0.131283 | 0.6975 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.036629 | 0.021175 | 0.5781 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.035217 | 0.020892 | 0.5932 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.090142 | 0.062492 | 0.6933 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.096625 | 0.065338 | 0.6762 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.126046 | 0.085842 | 0.6810 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.087625 | 0.092063 | 1.0506 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.188304 | 0.131954 | 0.7007 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.037225 | 0.022246 | 0.5976 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.035646 | 0.021300 | 0.5975 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.089008 | 0.063308 | 0.7113 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.096654 | 0.064858 | 0.6710 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.125271 | 0.085871 | 0.6855 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.178333 | 0.546258 | 3.0631 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.031504 | 0.086346 | 2.7408 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.031563 | 0.086204 | 2.7312 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.086871 | 0.265171 | 3.0525 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.058425 | 0.068358 | 1.1700 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.161592 | 0.184762 | 1.1434 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.208937 | 0.233033 | 1.1153 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.088808 | 0.264113 | 2.9740 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.090054 | 0.259138 | 2.8776 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.111121 | 0.332779 | 2.9947 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.102417 | 0.064317 | 0.6280 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.373329 | 0.201825 | 0.5406 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.072475 | 0.029629 | 0.4088 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.070671 | 0.028567 | 0.4042 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.177904 | 0.090658 | 0.5096 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.104737 | 0.108133 | 1.0324 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.298167 | 0.310571 | 1.0416 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.382850 | 0.393113 | 1.0268 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.186996 | 0.094738 | 0.5066 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.196238 | 0.315225 | 1.6063 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.235133 | 0.122800 | 0.5223 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000138 | 0.000272 | 1.9757 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000125 | 0.000092 | 0.7391 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.001025 | 0.001005 | 0.9797 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000234 | 0.001019 | 4.3525 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000289 | 0.000692 | 2.3968 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.092437 | 1.044625 | 11.3009 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.018317 | 0.154917 | 8.4577 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.011650 | 0.154542 | 13.2654 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.035071 | 0.464029 | 13.2312 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000072 | 0.000068 | 0.9478 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000005 | 0.000005 | 1.0917 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000105 | 0.000072 | 0.6892 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.077842 | 0.043679 | 0.5611 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000039 | 0.000067 | 1.7021 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000002 | 0.000008 | 4.0096 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.270171 | 0.118933 | 0.4402 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.225104 | 0.174767 | 0.7764 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.034708 | 0.026079 | 0.7514 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.034429 | 0.026550 | 0.7712 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.105937 | 0.082679 | 0.7805 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.105479 | 0.082829 | 0.7853 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.141842 | 0.110100 | 0.7762 |  |
| MATCH_TEMPLATE | METHOD_0 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.425679 | 1.071400 | 0.7515 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_1 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.477967 | 1.078450 | 0.7297 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_2 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.297563 | 0.747358 | 0.5760 | phase2_p0_representative_case;correctness=upstream_pass |
| MATCH_TEMPLATE | METHOD_3 | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 320x240/16x16 | 1.483625 | 0.929508 | 0.6265 | phase2_p0_representative_case;correctness=upstream_pass |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.427317 | 0.252542 | 0.5910 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.034620 | 0.034519 | 0.9971 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.315921 | 0.060737 | 0.1923 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.208683 | 0.151746 | 0.7272 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 2.491413 | 6.425404 | 2.5790 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.321458 | 0.739812 | 2.3014 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.479896 | 0.732096 | 1.5255 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.189150 | 3.253971 | 2.7364 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 4.639450 | 5.440238 | 1.1726 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.547196 | 0.703600 | 1.2858 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.699362 | 0.749113 | 1.0711 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.960558 | 2.153408 | 1.0984 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.095854 | 0.082725 | 0.8630 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.266083 | 0.243454 | 0.9150 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | continuous | 480x640 | 0.064458 | 0.057875 | 0.8979 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | neon | neon | resize_linear_u8c3:map=fixed_q16_q8;layout=flat_c3;load=neon_contiguous;gather=tbl2;interpolate=fixed8_vertical_horizontal;store=neon_contiguous;tail=fixed_scalar | CV_8U | 3 | roi | 479x641 | 0.059575 | 0.055300 | 0.9282 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.134208 | 0.086908 | 0.6476 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.019887 | 0.013000 | 0.6537 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.019633 | 0.012983 | 0.6613 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.060829 | 0.040267 | 0.6620 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.128833 | 0.100758 | 0.7821 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.128308 | 0.101529 | 0.7913 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | neon | neon | scharr3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.092979 | 0.114875 | 1.2355 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.242667 | 0.590583 | 2.4337 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.040625 | 0.086004 | 2.1170 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.040296 | 0.085758 | 2.1282 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.116392 | 0.260487 | 2.2380 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.079312 | 0.078696 | 0.9922 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.228958 | 0.205213 | 0.8963 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.300662 | 0.255521 | 0.8499 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.118287 | 0.264479 | 2.2359 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.116254 | 0.253321 | 2.1790 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.149287 | 0.330996 | 2.2172 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 1080x1920 | 0.525742 | 0.826067 | 1.5712 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 479x641 | 0.086692 | 0.108508 | 1.2517 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.086829 | 0.107896 | 1.2426 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 1 | continuous | 720x1280 | 0.246146 | 0.319079 | 1.2963 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 3 | continuous | 480x640 | 0.266083 | 0.318546 | 1.1972 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | neon | neon | sobel3_u8:border=scalar;interior=neon;store=f32;tail=neon_overlap | CV_8U | 4 | continuous | 480x640 | 0.356425 | 0.423900 | 1.1893 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | neon | neon | spatial_gradient3_u8c1:border=scalar;interior=neon;store=dx_s16+dy_s16;tail=neon_overlap | CV_8U | 1 | continuous | 480x640 | 0.052171 | 0.034813 | 0.6673 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.124188 | 0.165513 | 1.3328 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.097321 | 0.128267 | 1.3180 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.064625 | 0.059237 | 0.9166 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.035608 | 0.035704 | 1.0027 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.004967 | 0.005004 | 1.0076 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004958 | 0.005029 | 1.0143 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.015563 | 0.015533 | 0.9981 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.177967 | 0.167762 | 0.9427 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.442300 | 1.955346 | 4.4209 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.071362 | 0.298354 | 4.1808 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.070829 | 0.285562 | 4.0317 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.201254 | 0.875467 | 4.3501 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.944221 | 0.491212 | 0.5202 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 1.294292 | 0.677558 | 0.5235 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 1.438092 | 0.786346 | 0.5468 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.229208 | 0.779300 | 3.4000 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.317150 | 0.479854 | 1.5130 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 15.023988 | 6.486713 | 0.4318 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 2.396488 | 1.025950 | 0.4281 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.273213 | 1.013387 | 0.4458 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 6.684396 | 2.887812 | 0.4320 | Shared fixed coordinate block and U8 bilinear sampling path |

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
