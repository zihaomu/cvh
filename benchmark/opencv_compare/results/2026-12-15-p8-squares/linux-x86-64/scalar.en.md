# cvh P8 follow-up forced scalar vs OpenCV on Linux Intel Xeon Platinum 8370C

[Review and limitations](../README.md) · [Raw CSV](scalar.csv) · [Metadata](scalar.meta.json)

Generated at (UTC): `2026-12-15 09:14:47Z`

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
- CPU: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `898c8e0647af863e3664a0dab3f6d7aa3eec3379`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `scalar.csv`; metadata: `scalar.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.3173`; median: `0.4557`.
- CVH faster: `79`; OpenCV faster or equal: `290`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.2882 | 0.4342 | 38 | 145 |
| imgproc | 186 | 0.3488 | 0.5159 | 41 | 145 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | OpenCV `~4.85x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~2.34x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~3.45x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~5.57x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | OpenCV `~1.25x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~27.40x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.62x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.24x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.68x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | scalar | unknown | 1 | 0.1265 | OpenCV `7.91x` |
| ADD | scalar | scalar | unknown | 16 | 0.5693 | OpenCV `1.76x` |
| BITWISE_AND | phase1_public_header | scalar | unknown | 1 | 0.0576 | OpenCV `17.37x` |
| BITWISE_NOT | phase1_public_header | scalar | unknown | 1 | 0.0461 | OpenCV `21.71x` |
| BITWISE_OR | phase1_public_header | scalar | unknown | 1 | 0.0845 | OpenCV `11.84x` |
| BITWISE_XOR | phase1_public_header | scalar | unknown | 1 | 0.0657 | OpenCV `15.23x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.9771 | OpenCV `1.02x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.7270 | OpenCV `1.38x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3440 | OpenCV `2.91x` |
| CONVERT_FP16 | phase1_public_header | scalar | unknown | 1 | 0.1420 | OpenCV `7.04x` |
| CONVERT_SCALE_ABS | phase1_public_header | scalar | unknown | 1 | 0.2220 | OpenCV `4.50x` |
| COPY_TO | phase1_public_header | scalar | unknown | 1 | 0.6302 | OpenCV `1.59x` |
| COUNT_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 0.0058 | OpenCV `173.79x` |
| DIVIDE | scalar | scalar | unknown | 16 | 0.1431 | OpenCV `6.99x` |
| EXP | phase1_public_header | scalar | unknown | 1 | 0.4397 | OpenCV `2.27x` |
| EXTRACT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.1075 | OpenCV `9.30x` |
| FIND_NON_ZERO | phase1_public_header | scalar | unknown | 3 | 0.3815 | OpenCV `2.62x` |
| FLIP | phase1_public_header | scalar | unknown | 1 | 0.4565 | OpenCV `2.19x` |
| FLIP_ND | phase1_public_header | scalar | unknown | 1 | 1.4003 | CVH `1.40x` |
| GEMM | gemm_nn, gemm_nn_packed_b | scalar | unknown | 10 | 0.2060 | OpenCV `4.85x` |
| HAS_NON_ZERO | phase1_public_header | scalar | unknown | 1 | 2.1846 | CVH `2.18x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0258 | CVH `1.03x` |
| INSERT_CHANNEL | phase1_public_header | scalar | unknown | 1 | 0.1069 | OpenCV `9.35x` |
| IN_RANGE | phase1_public_header | scalar | unknown | 1 | 0.1096 | OpenCV `9.13x` |
| LOG | phase1_public_header | scalar | unknown | 1 | 0.2344 | OpenCV `4.27x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 1.0116 | CVH `1.01x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.9874 | OpenCV `1.01x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 1.0175 | CVH `1.02x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1391 | OpenCV `7.19x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.4863 | OpenCV `2.06x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.0393 | CVH `1.04x` |
| MAX | phase1_public_header | scalar | unknown | 1 | 0.9934 | OpenCV `1.01x` |
| MEAN | phase1_public_header | scalar | unknown | 1 | 0.1182 | OpenCV `8.46x` |
| MEAN_STD_DEV | phase1_public_header | scalar | unknown | 1 | 0.0225 | OpenCV `44.35x` |
| MIN | phase1_public_header | scalar | unknown | 1 | 0.9614 | OpenCV `1.04x` |
| MIN_MAX_IDX | phase1_public_header | scalar | unknown | 1 | 0.0311 | OpenCV `32.10x` |
| MIN_MAX_LOC | phase1_public_header | scalar | unknown | 1 | 0.0309 | OpenCV `32.38x` |
| MIX_CHANNELS | phase1_public_header | scalar | unknown | 1 | 0.1078 | OpenCV `9.27x` |
| MULTIPLY | scalar | scalar | unknown | 16 | 0.9976 | OpenCV `1.00x` |
| NORM | phase1_public_header | scalar | unknown | 6 | 0.0274 | OpenCV `36.55x` |
| NORMALIZE | phase1_public_header | scalar | unknown | 4 | 0.0391 | OpenCV `25.58x` |
| PATCH_NANS | phase1_public_header | scalar | unknown | 1 | 1.1686 | CVH `1.17x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9776 | OpenCV `1.02x` |
| POW | phase1_public_header | scalar | unknown | 1 | 0.1689 | OpenCV `5.92x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1717 | OpenCV `5.83x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.2677 | OpenCV `3.74x` |
| REDUCE | phase1_public_header | scalar | unknown | 10 | 0.0455 | OpenCV `21.96x` |
| REDUCE_ARG_MAX | phase1_public_header | scalar | unknown | 1 | 0.2898 | OpenCV `3.45x` |
| REDUCE_ARG_MIN | phase1_public_header | scalar | unknown | 1 | 0.2285 | OpenCV `4.38x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.9898 | OpenCV `1.01x` |
| ROTATE | phase1_public_header | scalar | unknown | 1 | 0.4557 | OpenCV `2.19x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 1.0110 | CVH `1.01x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.2871 | OpenCV `3.48x` |
| SUBTRACT | scalar | scalar | unknown | 16 | 0.5706 | OpenCV `1.75x` |
| SUM | phase1_public_header | scalar | unknown | 1 | 0.1174 | OpenCV `8.52x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 3.2324 | CVH `3.23x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 2.1325 | CVH `2.13x` |
| TRANSPOSE | scalar | scalar | unknown | 16 | 0.2477 | OpenCV `4.04x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0141 | CVH `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0567 | OpenCV `17.64x` |
| ACCUMULATE_PRODUCT | phase1_public_header | public_header_baseline | unknown | 1 | 0.0637 | OpenCV `15.71x` |
| ACCUMULATE_SQUARE | phase1_public_header | public_header_baseline | unknown | 1 | 0.0491 | OpenCV `20.37x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | public_header_baseline | unknown | 1 | 0.0754 | OpenCV `13.27x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | scalar | unknown | 1 | 0.2841 | OpenCV `3.52x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0489 | OpenCV `20.45x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.1777 | CVH `1.18x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.8399 | OpenCV `1.19x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.3668 | OpenCV `2.73x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.3059 | OpenCV `3.27x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 4.1116 | CVH `4.11x` |
| BOX_FILTER | box3x3 | scalar | unknown | 10 | 0.7091 | OpenCV `1.41x` |
| BUILD_PYRAMID | phase1_public_header | scalar | unknown | 1 | 0.1545 | OpenCV `6.47x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.4686 | OpenCV `2.13x` |
| CANNY | canny_ring_nms | scalar | unknown | 4 | 0.5245 | OpenCV `1.91x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.5994 | OpenCV `1.67x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4531 | OpenCV `2.21x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 0.7194 | OpenCV `1.39x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 1.2150 | CVH `1.22x` |
| CONVERT_MAPS | phase1_public_header | public_header_baseline | unknown | 1 | 0.0067 | OpenCV `150.29x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.7082 | OpenCV `1.41x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.8277 | OpenCV `1.21x` |
| CREATE_HANNING_WINDOW | phase1_public_header | scalar | unknown | 1 | 4.7604 | CVH `4.76x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | scalar | unknown | 17 | 0.1853 | OpenCV `5.40x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2222 | OpenCV `4.50x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0718 | OpenCV `13.94x` |
| DILATE | morph_rect3x3 | scalar | unknown | 6 | 0.0218 | OpenCV `45.80x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8655 | OpenCV `1.16x` |
| ERODE | morph_rect3x3 | scalar | unknown | 6 | 0.0217 | OpenCV `46.07x` |
| FILTER2D | cross3_direct | scalar | unknown | 10 | 0.3453 | OpenCV `2.90x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.5717 | OpenCV `1.75x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | scalar | unknown | 10 | 1.3681 | CVH `1.37x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.1693 | CVH `2.17x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 0.8846 | OpenCV `1.13x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 1.0044 | CVH `1.00x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 2.5871 | CVH `2.59x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.7185 | CVH `2.72x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 6.6106 | CVH `6.61x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.9791 | CVH `1.98x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 2.3831 | CVH `2.38x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.9813 | OpenCV `1.02x` |
| INTEGRAL | phase1_public_header | public_header_baseline | unknown | 1 | 0.0448 | OpenCV `22.33x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.3441 | CVH `2.34x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.4232 | CVH `2.42x` |
| LAPLACIAN | derivative3_direct | scalar | unknown | 1 | 0.0199 | OpenCV `50.37x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5724 | OpenCV `1.75x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.1074 | OpenCV `9.31x` |
| MEDIAN_BLUR | median_u8_c1_histogram | scalar | unknown | 1 | 0.0350 | OpenCV `28.60x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 5.4031 | CVH `5.40x` |
| PYR_DOWN | phase1_public_header | scalar | unknown | 1 | 0.2910 | OpenCV `3.44x` |
| PYR_UP | phase1_public_header | scalar | unknown | 1 | 0.1285 | OpenCV `7.78x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.9079 | OpenCV `1.10x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | scalar | unknown | 10 | 0.1357 | OpenCV `7.37x` |
| SCHARR | derivative3_direct | scalar | unknown | 1 | 0.0079 | OpenCV `126.95x` |
| SEP_FILTER2D | binomial3_typed | scalar | unknown | 10 | 0.2656 | OpenCV `3.76x` |
| SOBEL | derivative_convolve | scalar | unknown | 6 | 0.1022 | OpenCV `9.79x` |
| SPATIAL_GRADIENT | spatial_gradient3 | scalar | unknown | 1 | 0.0281 | OpenCV `35.64x` |
| SQR_BOX_FILTER | phase1_public_header | scalar | unknown | 1 | 1.4685 | CVH `1.47x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.9016 | CVH `1.90x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 0.1319 | OpenCV `7.58x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.6475 | OpenCV `1.54x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.9430 | CVH `1.94x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.2808 | OpenCV `3.56x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.672099 | 0.085011 | 0.1265 | phase1_representative_case |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.816211 | 0.812379 | 0.9953 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.115544 | 0.114403 | 0.9901 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.114879 | 0.114572 | 0.9973 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.346544 | 0.348981 | 1.0070 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.694209 | 4.568221 | 0.9732 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.349137 | 0.345533 | 0.9897 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.344920 | 0.344384 | 0.9984 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.289713 | 1.243106 | 0.9639 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.448636 | 0.194774 | 0.4341 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.066354 | 0.008730 | 0.1316 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.066073 | 0.010173 | 0.1540 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.199933 | 0.090104 | 0.4507 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.361742 | 0.588691 | 0.4323 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.201015 | 0.084403 | 0.4199 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.199610 | 0.085368 | 0.4277 | correctness=upstream_pass |
| ADD | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.599672 | 0.258705 | 0.4314 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.476839 | 0.085046 | 0.0576 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.082708 | 0.049862 | 0.0461 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.008674 | 0.085184 | 0.0845 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.297331 | 0.085171 | 0.0657 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.010431 | 0.010192 | 0.9771 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006349 | 0.004616 | 0.7270 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.646846 | 0.222521 | 0.3440 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.358311 | 0.050890 | 0.1420 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.658251 | 0.146143 | 0.2220 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.365800 | 0.230540 | 0.6302 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.644058 | 0.003706 | 0.0058 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.861753 | 0.866015 | 1.0049 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.115543 | 0.114012 | 0.9867 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.115680 | 0.115292 | 0.9966 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.348725 | 0.348909 | 1.0005 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.673346 | 4.731935 | 1.0125 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.348608 | 0.344384 | 0.9879 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.344303 | 0.344652 | 1.0010 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.363050 | 1.389878 | 1.0197 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 22.010206 | 0.449373 | 0.0204 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 3.250102 | 0.066215 | 0.0204 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.252083 | 0.066166 | 0.0203 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 9.777789 | 0.200599 | 0.0205 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 66.105232 | 1.357733 | 0.0205 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 9.781025 | 0.199654 | 0.0204 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 9.774509 | 0.199807 | 0.0204 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 29.361552 | 0.603048 | 0.0205 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.803508 | 0.353295 | 0.4397 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.889401 | 0.095640 | 0.1075 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.623823 | 0.182848 | 0.2931 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.187001 | 0.761743 | 0.6417 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.624164 | 0.184244 | 0.2952 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.367543 | 0.167797 | 0.4565 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.363512 | 0.509031 | 1.4003 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.755775 | 0.462636 | 0.2635 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 16.880976 | 3.911533 | 0.2317 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 1.221841 | 0.197611 | 0.1617 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.794778 | 0.241278 | 0.3036 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 154.828013 | 30.963073 | 0.2000 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 128x128x128 | 1.756895 | 0.298549 | 0.1699 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x256x256 | 16.885880 | 3.582330 | 0.2121 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 256x32x256 | 1.222857 | 0.196547 | 0.1607 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 32x512x64 | 0.802577 | 0.158642 | 0.1977 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | scalar | unknown | scalar | CV_32F | 1 | continuous | 512x512x512 | 142.055372 | 28.460594 | 0.2003 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.000030 | 0.000065 | 2.1846 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.009376 | 0.009619 | 1.0258 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.892923 | 0.095464 | 0.1069 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | scalar | unknown | inrange:bounds=scalar;load=scalar;channel_reduce=scalar | CV_8U | 3 | continuous | 480x640 | 2.556104 | 0.280118 | 0.1096 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.914071 | 0.214263 | 0.2344 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.130139 | 0.130987 | 1.0065 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006747 | 0.006620 | 0.9812 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006298 | 0.006594 | 1.0470 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.052634 | 0.053313 | 1.0129 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.341916 | 0.342600 | 1.0020 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.037342 | 0.037417 | 1.0020 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.039192 | 0.036992 | 0.9439 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.150778 | 0.151252 | 1.0031 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.129575 | 0.130018 | 1.0034 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006614 | 0.006646 | 1.0048 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006178 | 0.006459 | 1.0455 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.050315 | 0.051161 | 1.0168 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000014 | 0.000002 | 0.1401 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000014 | 0.000002 | 0.1401 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000015 | 0.000002 | 0.1361 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000014 | 0.000002 | 0.1401 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000051 | 0.000025 | 0.4863 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000051 | 0.000025 | 0.4860 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000051 | 0.000025 | 0.4863 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000051 | 0.000025 | 0.4866 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.073421 | 0.074356 | 1.0127 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.007917 | 0.007468 | 0.9432 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.006232 | 0.007065 | 1.1337 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.018618 | 0.020056 | 1.0773 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.085621 | 0.085058 | 0.9934 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 2.997075 | 0.354303 | 0.1182 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | scalar | unknown | mean_stddev:load=scalar;accumulate=welford_long_double | CV_32F | 3 | continuous | 480x640 | 6.537616 | 0.147415 | 0.0225 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.087841 | 0.084449 | 0.9614 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.003632 | 0.031262 | 0.0311 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.997482 | 0.030808 | 0.0309 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.683833 | 0.289398 | 0.1078 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.863872 | 0.862105 | 0.9980 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.115457 | 0.115974 | 1.0045 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.115449 | 0.114619 | 0.9928 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.349968 | 0.349103 | 0.9975 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.556481 | 4.613159 | 1.0124 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.349303 | 0.349931 | 1.0018 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.345926 | 0.344687 | 0.9964 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.302473 | 1.331551 | 1.0223 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.195362 | 0.196866 | 1.0077 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.022210 | 0.022282 | 1.0032 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.022128 | 0.022228 | 1.0045 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.088836 | 0.087116 | 0.9806 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 0.604366 | 0.596484 | 0.9870 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.089963 | 0.085250 | 0.9476 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.086156 | 0.086836 | 1.0079 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.265112 | 0.265044 | 0.9997 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.344928 | 0.072231 | 0.0537 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 0.947964 | 0.014147 | 0.0149 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.597409 | 0.074606 | 0.0467 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.731602 | 0.025544 | 0.0148 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | scalar | unknown | norm:input=diff;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.624416 | 0.074437 | 0.0458 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | scalar | unknown | norm:input=single;load=scalar;accumulate=long_double | CV_32F | 1 | continuous | 480x640 | 1.673549 | 0.027729 | 0.0166 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 2.579128 | 0.111662 | 0.0433 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 3.355343 | 0.113422 | 0.0338 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 3.294735 | 0.116102 | 0.0352 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | scalar | unknown | normalize:reduce=scalar;apply=scalar | CV_32F | 1 | continuous | 480x640 | 2.654549 | 0.120190 | 0.0453 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.032428 | 0.037897 | 1.1686 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.071474 | 0.069875 | 0.9776 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 3.935240 | 0.664529 | 0.1689 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 3.715955 | 0.681123 | 0.1833 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 4.404104 | 0.708027 | 0.1608 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.275494 | 0.045815 | 0.1663 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.415400 | 0.313563 | 0.2215 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.824002 | 0.428857 | 0.5205 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.367803 | 0.017560 | 0.0128 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.462380 | 0.025819 | 0.0177 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.435717 | 0.025779 | 0.0180 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.488992 | 0.025763 | 0.0173 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.321257 | 0.017342 | 0.0131 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.383478 | 0.016941 | 0.0122 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.493414 | 0.954470 | 0.6391 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.450360 | 0.946219 | 0.6524 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.479926 | 0.954836 | 0.6452 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | scalar | unknown | reduce:load=scalar;accumulate=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 1.356430 | 0.017053 | 0.0126 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.020007 | 0.295633 | 0.2898 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 1.228030 | 0.280549 | 0.2285 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.007983 | 0.007902 | 0.9898 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | scalar | unknown | rotate90_cw:transpose=scalar;flip=scalar;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.849295 | 0.387023 | 0.4557 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.366745 | 0.370779 | 1.0110 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.265925 | 0.076337 | 0.2871 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 0.825813 | 0.867074 | 1.0500 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.116080 | 0.114983 | 0.9906 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.114682 | 0.114679 | 1.0000 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 0.347438 | 0.346904 | 0.9985 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 4.644126 | 4.634140 | 0.9979 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.350696 | 0.352312 | 1.0046 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.343917 | 0.344915 | 1.0029 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 1.326408 | 1.257569 | 0.9481 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.448904 | 0.197357 | 0.4396 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.066896 | 0.008740 | 0.1306 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.066307 | 0.010161 | 0.1532 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.200386 | 0.086647 | 0.4324 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.363885 | 0.591871 | 0.4340 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.201279 | 0.084319 | 0.4189 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.199614 | 0.085377 | 0.4277 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.599910 | 0.258289 | 0.4305 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.017914 | 0.354294 | 0.1174 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000003 | 0.000009 | 3.2324 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.061978 | 0.132171 | 2.1325 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 1080x1920 | 4.688794 | 1.196761 | 0.2552 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 479x641 | 0.473158 | 0.119561 | 0.2527 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.469721 | 0.145168 | 0.3091 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 1 | continuous | 720x1280 | 1.500495 | 0.434738 | 0.2897 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 12.067011 | 5.740980 | 0.4758 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.685910 | 0.393525 | 0.5737 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.815826 | 0.377716 | 0.4630 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 4.448334 | 2.958291 | 0.6650 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 2.972874 | 0.264329 | 0.0889 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.424559 | 0.022488 | 0.0530 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.420035 | 0.020192 | 0.0481 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.276647 | 0.099907 | 0.0783 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 5.857321 | 1.650624 | 0.2818 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.509082 | 0.222975 | 0.4380 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.517948 | 0.225989 | 0.4363 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 1.688250 | 0.733029 | 0.4342 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.006444 | 0.006535 | 1.0141 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.630440 | 0.035736 | 0.0567 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.813585 | 0.051803 | 0.0637 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.741007 | 0.036383 | 0.0491 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.494864 | 0.037298 | 0.0754 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.459388 | 0.414621 | 0.2841 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 9.404517 | 0.459838 | 0.0489 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.555672 | 3.009907 | 1.1777 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.028260 | 0.023734 | 0.8399 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 5.960214 | 2.186271 | 0.3668 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 3.175987 | 0.971407 | 0.3059 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.002447 | 0.010060 | 4.1116 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.717950 | 0.326782 | 0.4552 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.118588 | 0.055302 | 0.4663 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.115810 | 0.052415 | 0.4526 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.324907 | 0.154827 | 0.4765 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.110713 | 0.168331 | 1.5204 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.316927 | 0.708979 | 2.2370 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.423921 | 0.923771 | 2.1791 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.333114 | 0.147746 | 0.4435 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.397908 | 0.165904 | 0.4169 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.437126 | 0.223815 | 0.5120 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.548145 | 0.084664 | 0.1545 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.052576 | 0.024639 | 0.4686 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 68.685784 | 36.249651 | 0.5278 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 10.002366 | 5.206183 | 0.5205 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 10.023494 | 5.233622 | 0.5221 |  |
| CANNY | aperture3_l1 | canny_ring_nms | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 30.359107 | 16.019612 | 0.5277 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000375 | 0.000241 | 0.6441 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000320 | 0.000261 | 0.8148 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000302 | 0.000160 | 0.5296 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000691 | 0.000321 | 0.4644 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.141569 | 0.064148 | 0.4531 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.425850 | 0.306340 | 0.7194 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.018880 | 0.022939 | 1.2150 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 2 | continuous | 480x640 | 31.233219 | 0.207823 | 0.0067 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.277555 | 0.196557 | 0.7082 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.139847 | 0.133488 | 0.9545 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.015890 | 0.008893 | 0.5597 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.015958 | 0.008295 | 0.5198 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.059330 | 0.054176 | 0.9131 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.086725 | 0.079563 | 0.9174 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.245201 | 0.238378 | 0.9722 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.324207 | 0.317594 | 0.9796 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.059351 | 0.052026 | 0.8766 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.085750 | 0.080504 | 0.9388 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.000822 | 0.003912 | 4.7604 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.453836 | 0.064739 | 0.1426 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.215557 | 0.153730 | 0.7132 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 1.019375 | 0.545465 | 0.5351 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.156417 | 0.089365 | 0.5713 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.151015 | 0.080756 | 0.5348 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 0.451757 | 0.241037 | 0.5336 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.157653 | 0.092081 | 0.5841 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 0.816791 | 0.113887 | 0.1394 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.274972 | 0.240095 | 0.8732 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.187193 | 0.050466 | 0.2696 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 3.136228 | 0.156931 | 0.0500 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 0.876603 | 0.657314 | 0.7498 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.399406 | 0.084782 | 0.2123 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 6.347196 | 0.094447 | 0.0149 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 3.630352 | 0.092234 | 0.0254 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 6.546048 | 0.155086 | 0.0237 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 3.599972 | 0.106464 | 0.0296 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.418144 | 0.092914 | 0.2222 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.928826 | 0.138405 | 0.0718 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 11.760968 | 0.228582 | 0.0194 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.748581 | 0.040370 | 0.0231 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.745469 | 0.033173 | 0.0190 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 5.227494 | 0.100537 | 0.0192 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.899492 | 0.092508 | 0.0237 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 4.951549 | 0.137817 | 0.0278 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.220254 | 0.190620 | 0.8655 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 11.853702 | 0.229507 | 0.0194 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.765354 | 0.041108 | 0.0233 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.770111 | 0.032787 | 0.0185 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 5.278728 | 0.100537 | 0.0190 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.983082 | 0.097312 | 0.0244 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 5.080564 | 0.136786 | 0.0269 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 2.857378 | 0.894166 | 0.3129 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.431526 | 0.136844 | 0.3171 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.431874 | 0.135614 | 0.3140 |  |
| FILTER2D | 3x3_replicate | cross3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.272540 | 0.403694 | 0.3172 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.254954 | 0.102722 | 0.4029 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.749674 | 0.339774 | 0.4532 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.996317 | 0.438199 | 0.4398 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.277096 | 0.397794 | 0.3115 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 1.276906 | 0.399206 | 0.3126 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 1.700615 | 0.529787 | 0.3115 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.145755 | 0.083323 | 0.5717 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 0.525770 | 0.844768 | 1.6067 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.103973 | 0.138757 | 1.3345 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.099366 | 0.137293 | 1.3817 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.248772 | 0.391407 | 1.5734 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.152200 | 0.171304 | 1.1255 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.441021 | 0.552429 | 1.2526 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.590926 | 0.736436 | 1.2462 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.255309 | 0.368709 | 1.4442 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 0.312682 | 0.420034 | 1.3433 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.328128 | 0.474225 | 1.4452 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000195 | 0.000423 | 2.1693 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000231 | 0.000204 | 0.8846 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.003176 | 0.003190 | 1.0044 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000628 | 0.001623 | 2.5871 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000427 | 0.001162 | 2.7185 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.395808 | 2.492778 | 6.2979 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.052653 | 0.368743 | 7.0033 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.053693 | 0.374138 | 6.9681 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.178475 | 1.109018 | 6.2139 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000069 | 0.000137 | 1.9791 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000007 | 0.000017 | 2.3831 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000344 | 0.000338 | 0.9813 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 1.055047 | 0.047255 | 0.0448 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000061 | 0.000143 | 2.3441 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000010 | 0.000024 | 2.4232 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 14.464977 | 0.287174 | 0.0199 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 1.330096 | 0.775933 | 0.5834 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.197991 | 0.109738 | 0.5543 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.201868 | 0.112124 | 0.5554 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.599246 | 0.345014 | 0.5757 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.592937 | 0.345294 | 0.5823 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.787883 | 0.460056 | 0.5839 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 20.021451 | 2.175177 | 0.1086 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 20.338203 | 2.275516 | 0.1119 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 19.573207 | 1.730563 | 0.0884 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 19.896488 | 2.467672 | 0.1240 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median_u8_c1_histogram | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 14.440175 | 0.504984 | 0.0350 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.018853 | 0.101865 | 5.4031 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.261420 | 0.367026 | 0.2910 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.486500 | 0.319613 | 0.1285 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 5.782130 | 11.402043 | 1.9719 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.741791 | 1.171348 | 1.5791 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.174621 | 1.147230 | 0.9767 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.793837 | 3.747131 | 1.3412 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 15.303363 | 10.938143 | 0.7148 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 2.158001 | 1.204986 | 0.5584 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.530173 | 1.196568 | 0.4729 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 6.964503 | 4.174464 | 0.5994 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.260419 | 0.163075 | 0.6262 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.907797 | 0.475997 | 0.5243 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.917982 | 0.328278 | 0.3576 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 1.298579 | 0.327973 | 0.2526 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 19.988468 | 0.371699 | 0.0186 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 2.960099 | 0.063340 | 0.0214 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 2.978077 | 0.058129 | 0.0195 |  |
| RESIZE | linear_half_u8c1 | resize_linear | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 8.891004 | 0.186907 | 0.0210 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.257127 | 0.170298 | 0.6623 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.255803 | 0.169484 | 0.6626 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 13.001214 | 0.102406 | 0.0079 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 3.871669 | 0.696493 | 0.1799 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.580413 | 0.109524 | 0.1887 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.580910 | 0.109517 | 0.1885 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 1.720359 | 0.311819 | 0.1813 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.212312 | 0.132042 | 0.6219 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.645496 | 0.387872 | 0.6009 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 0.836187 | 0.570106 | 0.6818 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.721547 | 0.309795 | 0.1800 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | scalar | unknown | scalar | CV_8U | 3 | roi | 479x641 | 1.721094 | 0.315121 | 0.1831 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.298118 | 0.412773 | 0.1796 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 9.312526 | 0.746759 | 0.0802 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 1.304365 | 0.109506 | 0.0840 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 1.299862 | 0.102192 | 0.0786 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 3.929047 | 0.330149 | 0.0840 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 2.109662 | 0.330482 | 0.1567 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.723753 | 0.444502 | 0.1632 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.153379 | 0.088483 | 0.0281 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.229471 | 0.336970 | 1.4685 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.199861 | 0.380061 | 1.9016 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 4.009599 | 0.239656 | 0.0598 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.660392 | 0.132694 | 0.2009 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.097612 | 0.012719 | 0.1303 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.097936 | 0.012957 | 0.1323 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.294967 | 0.056789 | 0.1925 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.838728 | 0.543112 | 0.6475 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.048819 | 5.678810 | 5.4145 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.189807 | 0.870066 | 4.5839 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.193156 | 0.942482 | 4.8794 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.492393 | 2.518517 | 5.1149 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 2.741891 | 1.449449 | 0.5286 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.548023 | 1.849447 | 0.5213 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 4.098881 | 2.472335 | 0.6032 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.527745 | 1.199565 | 2.2730 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.610879 | 1.030461 | 1.6868 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 51.888698 | 14.683100 | 0.2830 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 7.623452 | 2.166832 | 0.2842 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 7.636318 | 2.122767 | 0.2780 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 23.025088 | 6.399112 | 0.2779 | Shared fixed coordinate block and U8 bilinear sampling path |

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
