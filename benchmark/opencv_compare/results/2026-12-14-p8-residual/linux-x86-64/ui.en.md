# cvh P8 follow-up forced UI vs OpenCV on Linux x86-64

[Review and limitations](../README.md) · [Raw CSV](ui.csv) · [Metadata](ui.meta.json)

Generated at (UTC): `2026-12-14 12:24:53Z`

## Scope

- `cvh` is a pure header-only library; every CVH row enters through the public `cvh::headers` API.
- The benchmark forces `OpenCVUIOnly`; the CVH implementation label is `cvh_ui`.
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
- CVH implementation: `cvh_ui`
- Sampling: `warmup=2, iters=10, repeats=5`
- Threads: `1`
- OpenMP: `dynamic=false, proc_bind=close`
- Host: `Linux x86_64`
- CPU: `AMD EPYC 7763 64-Core Processor`
- Compiler: `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- Build type: `Release`
- CVH commit: `bb1364a4573d62f1fce1e03494afd733f15823f2`
- OpenCV: `4.14.0`, commit `d48bf69f65444a13f8a34b8982b083c1b78fa0e8` + dirty
- Raw data: `ui.csv`; metadata: `ui.meta.json`

## Summary

- Total cases: `370`; valid: `369`; unsupported: `1`.
- `OpenCV/CVH` geometric mean: `0.7225`; median: `0.8757`.
- CVH faster: `115`; OpenCV faster or equal: `254`.

| Suite | Cases | geometric mean OpenCV/CVH | median | CVH faster | OpenCV faster/equal |
| --- | --- | --- | --- | --- | --- |
| core_mat | 183 | 0.8192 | 0.9855 | 65 | 118 |
| imgproc | 186 | 0.6385 | 0.6692 | 50 | 136 |

## Performance Priorities

The multipliers below are within-group geometric means for this run. They prioritize follow-up work and do not indicate API support status.

| Area | This Report | Investigation context | Follow-up Boundary |
| --- | --- | --- | --- |
| `GEMM` | CVH `~6.38x` | OpenCV WITH_LAPACK=OFF. This setting alone cannot identify the upstream kernel used by a case. | Keep the header-only boundary explicit when evaluating future improvements |
| filter / derivative | OpenCV `~1.14x` | CVH still has generic filter dispatch, border materialization, and intermediate-row processing; upstream specializes more deeply by type and kernel size | Prioritize shared row/column work and fused U8-to-S16/F32 kernels |
| nonlinear | OpenCV `~1.20x` | Repeated window scans are gone, but bilateral weight accumulation, the median lane network, and large-image cache behavior still lag | Separate pixel-kernel cost from memory-access cost using absolute runtime |
| pyramid | OpenCV `~1.37x` | The ring workspace and UI are in place, but C3 interleaving, boundary rows, and up/downsample writeback still trail specialized upstream kernels | Reuse the current ring infrastructure and avoid full-image temporaries |
| geometry | OpenCV `~1.21x` | Coordinate blocks are shared, but interpolation, border masks, and multi-channel gather/store still contain substantial scalar work | Extend U8 C1/C3/C4 interior SIMD without duplicating public kernels |
| reduction | OpenCV `~1.24x` | Fast paths mainly cover F32 C1; the matrix also includes multi-channel, dual-input, and high-precision paths | Split gates by variant; do not trade precision for a better aggregate ratio |
| P2 random / point transform | OpenCV `~2.38x` | Point transforms use prepacked channel-specialized spans; random fills use a lightweight 64-bit engine, hoisted distributions, and typed row kernels | Keep transform and random statistical/dispatch coverage stable |
| P2 regions / contours / shape | CVH `~1.12x` | Connected components use row-pointer union-find and fused statistics; contour discovery uses a mode-specialized row-indexed workspace | Keep label/statistics and contour ordering fixed, then continue with point transforms |
| P2 histogram / template | OpenCV `~3.49x` | No template-matching UI dispatch was recorded in this run | Prioritize template matching by absolute runtime, then histogram construction |

## CVH Dispatch Route Overview

Each operator summarizes the observed route as `CVH algorithm -> CVH dispatch -> Observed ISA`. The detailed tables also retain the stage-level `Kernel route` for every concrete benchmark case.

### `core_mat`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | phase1_public_header | opencv_ui | unknown | 1 | 0.8516 | OpenCV `1.17x` |
| ADD | opencv_ui | opencv_ui | unknown | 16 | 0.9874 | OpenCV `1.01x` |
| BITWISE_AND | phase1_public_header | opencv_ui | unknown | 1 | 1.0072 | CVH `1.01x` |
| BITWISE_NOT | phase1_public_header | opencv_ui | unknown | 1 | 0.9960 | OpenCV `1.00x` |
| BITWISE_OR | phase1_public_header | opencv_ui | unknown | 1 | 1.0044 | CVH `1.00x` |
| BITWISE_XOR | phase1_public_header | opencv_ui | unknown | 1 | 0.9879 | OpenCV `1.01x` |
| BORDER_INTERPOLATE | phase1_public_header | public_header_baseline | unknown | 1 | 1.4000 | CVH `1.40x` |
| BROADCAST | phase1_public_header | scalar | unknown | 1 | 0.8511 | OpenCV `1.17x` |
| CHECK_RANGE | phase1_public_header | public_header_baseline | unknown | 1 | 0.2843 | OpenCV `3.52x` |
| CONVERT_FP16 | phase1_public_header | opencv_ui | unknown | 1 | 1.1576 | CVH `1.16x` |
| CONVERT_SCALE_ABS | phase1_public_header | opencv_ui | unknown | 1 | 0.6326 | OpenCV `1.58x` |
| COPY_TO | phase1_public_header | opencv_ui | unknown | 1 | 4.9317 | CVH `4.93x` |
| COUNT_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.9744 | OpenCV `1.03x` |
| DIVIDE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.1541 | OpenCV `6.49x` |
| EXP | phase1_public_header | opencv_ui | unknown | 1 | 0.9775 | OpenCV `1.02x` |
| EXTRACT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 4.0038 | CVH `4.00x` |
| FIND_NON_ZERO | phase1_public_header | opencv_ui | unknown | 3 | 7.2548 | CVH `7.25x` |
| FLIP | phase1_public_header | opencv_ui | unknown | 1 | 3.3629 | CVH `3.36x` |
| FLIP_ND | phase1_public_header | opencv_ui | unknown | 1 | 13.4909 | CVH `13.49x` |
| GEMM | gemm_nn, gemm_nn_packed_b | opencv_ui | unknown | 10 | 6.3769 | CVH `6.38x` |
| HAS_NON_ZERO | phase1_public_header | opencv_ui | unknown | 1 | 0.8621 | OpenCV `1.16x` |
| HCONCAT | phase1_public_header | scalar | unknown | 1 | 0.9749 | OpenCV `1.03x` |
| INSERT_CHANNEL | phase1_public_header | opencv_ui | unknown | 1 | 2.5842 | CVH `2.58x` |
| IN_RANGE | phase1_public_header | opencv_ui | unknown | 1 | 0.4127 | OpenCV `2.42x` |
| LOG | phase1_public_header | opencv_ui | unknown | 1 | 0.7612 | OpenCV `1.31x` |
| MAT_CLONE | headers_baseline | headers_baseline | unknown | 4 | 0.9494 | OpenCV `1.05x` |
| MAT_CONVERTTO | headers_baseline | headers_baseline | unknown | 4 | 0.8729 | OpenCV `1.15x` |
| MAT_COPYTO | headers_baseline | headers_baseline | unknown | 4 | 0.9564 | OpenCV `1.05x` |
| MAT_CREATE | headers_baseline | headers_baseline | unknown | 4 | 0.1527 | OpenCV `6.55x` |
| MAT_RESHAPE | headers_baseline | headers_baseline | unknown | 4 | 0.3919 | OpenCV `2.55x` |
| MAT_SETTO | headers_baseline | headers_baseline | unknown | 4 | 1.3443 | CVH `1.34x` |
| MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.0032 | CVH `1.00x` |
| MEAN | phase1_public_header | opencv_ui | unknown | 1 | 0.4483 | OpenCV `2.23x` |
| MEAN_STD_DEV | phase1_public_header | opencv_ui | unknown | 1 | 0.1340 | OpenCV `7.46x` |
| MIN | phase1_public_header | opencv_ui | unknown | 1 | 0.9789 | OpenCV `1.02x` |
| MIN_MAX_IDX | phase1_public_header | opencv_ui | unknown | 1 | 0.9400 | OpenCV `1.06x` |
| MIN_MAX_LOC | phase1_public_header | opencv_ui | unknown | 1 | 0.9384 | OpenCV `1.07x` |
| MIX_CHANNELS | phase1_public_header | opencv_ui | unknown | 1 | 7.8335 | CVH `7.83x` |
| MULTIPLY | opencv_ui | opencv_ui | unknown | 16 | 0.9968 | OpenCV `1.00x` |
| NORM | phase1_public_header | opencv_ui | unknown | 6 | 0.6582 | OpenCV `1.52x` |
| NORMALIZE | phase1_public_header | opencv_ui | unknown | 4 | 0.6755 | OpenCV `1.48x` |
| PATCH_NANS | phase1_public_header | opencv_ui | unknown | 1 | 1.2121 | CVH `1.21x` |
| PERSPECTIVE_TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 0.9765 | OpenCV `1.02x` |
| POW | phase1_public_header | opencv_ui | unknown | 1 | 0.8515 | OpenCV `1.17x` |
| RANDN | header_fastpath | header_fastpath | unknown | 2 | 0.1575 | OpenCV `6.35x` |
| RANDU | header_fastpath | header_fastpath | unknown | 3 | 0.3335 | OpenCV `3.00x` |
| REDUCE | phase1_public_header | opencv_ui | unknown | 10 | 1.0966 | CVH `1.10x` |
| REDUCE_ARG_MAX | phase1_public_header | opencv_ui | unknown | 1 | 1.5827 | CVH `1.58x` |
| REDUCE_ARG_MIN | phase1_public_header | opencv_ui | unknown | 1 | 1.5067 | CVH `1.51x` |
| REPEAT | phase1_public_header | scalar | unknown | 1 | 0.8728 | OpenCV `1.15x` |
| ROTATE | phase1_public_header | opencv_ui | unknown | 1 | 0.3951 | OpenCV `2.53x` |
| SCALE_ADD | phase1_public_header | scalar | unknown | 1 | 0.5426 | OpenCV `1.84x` |
| SQRT | phase1_public_header | scalar | unknown | 1 | 0.1251 | OpenCV `7.99x` |
| SUBTRACT | opencv_ui | opencv_ui | unknown | 16 | 0.9953 | OpenCV `1.00x` |
| SUM | phase1_public_header | opencv_ui | unknown | 1 | 0.4480 | OpenCV `2.23x` |
| SWAP | phase1_public_header | public_header_baseline | unknown | 1 | 3.2733 | CVH `3.27x` |
| TRANSFORM | header_fastpath | header_fastpath | unknown | 1 | 2.5405 | CVH `2.54x` |
| TRANSPOSE | opencv_ui, scalar | opencv_ui, scalar | unknown | 16 | 0.4750 | OpenCV `2.11x` |
| VCONCAT | phase1_public_header | scalar | unknown | 1 | 1.0099 | CVH `1.01x` |

### `imgproc`

| Op | CVH algorithm | CVH dispatch | Observed ISA | Cases | geometric mean OpenCV/CVH | Leader |
| --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | phase1_public_header | opencv_ui | unknown | 1 | 0.6236 | OpenCV `1.60x` |
| ACCUMULATE_PRODUCT | phase1_public_header | opencv_ui | unknown | 1 | 0.5591 | OpenCV `1.79x` |
| ACCUMULATE_SQUARE | phase1_public_header | opencv_ui | unknown | 1 | 0.6129 | OpenCV `1.63x` |
| ACCUMULATE_WEIGHTED | phase1_public_header | opencv_ui | unknown | 1 | 0.6961 | OpenCV `1.44x` |
| ADAPTIVE_THRESHOLD | phase1_public_header | opencv_ui | unknown | 1 | 0.2751 | OpenCV `3.64x` |
| APPLY_COLOR_MAP | phase1_public_header | public_header_baseline | unknown | 1 | 0.0542 | OpenCV `18.44x` |
| APPROX_POLY_DP | public_header_scalar | public_header_scalar | unknown | 1 | 1.2182 | CVH `1.22x` |
| ARC_LENGTH | public_header_scalar | public_header_scalar | unknown | 1 | 0.5646 | OpenCV `1.77x` |
| BILATERAL_FILTER | bilateral_u8_c1_padded | scalar | unknown | 1 | 0.3823 | OpenCV `2.62x` |
| BLEND_LINEAR | phase1_public_header | public_header_baseline | unknown | 1 | 0.2573 | OpenCV `3.89x` |
| BOUNDING_RECT | public_header_scalar | public_header_scalar | unknown | 1 | 2.6573 | CVH `2.66x` |
| BOX_FILTER | box3x3 | opencv_ui | unknown | 10 | 0.6590 | OpenCV `1.52x` |
| BUILD_PYRAMID | phase1_public_header | opencv_ui | unknown | 1 | 1.1077 | CVH `1.11x` |
| CALC_HIST | header_fastpath | header_fastpath | unknown | 1 | 0.2992 | OpenCV `3.34x` |
| CANNY | canny_fused_gradient_ring_nms | opencv_ui | unknown | 4 | 0.7162 | OpenCV `1.40x` |
| COMPARE_HIST | header_fastpath | header_fastpath | unknown | 4 | 0.5825 | OpenCV `1.72x` |
| CONNECTED_COMPONENTS | public_header_scalar | public_header_scalar | unknown | 1 | 0.4286 | OpenCV `2.33x` |
| CONNECTED_COMPONENTS_WITH_STATS | public_header_scalar | public_header_scalar | unknown | 1 | 1.1380 | CVH `1.14x` |
| CONTOUR_AREA | public_header_scalar | public_header_scalar | unknown | 1 | 0.9941 | OpenCV `1.01x` |
| CONVERT_MAPS | phase1_public_header | opencv_ui | unknown | 1 | 0.7640 | OpenCV `1.31x` |
| CONVEX_HULL | public_header_scalar | public_header_scalar | unknown | 1 | 0.7268 | OpenCV `1.38x` |
| COPY_MAKE_BORDER | header_fastpath | header_fastpath | unknown | 9 | 0.6924 | OpenCV `1.44x` |
| CREATE_HANNING_WINDOW | phase1_public_header | opencv_ui | unknown | 1 | 2.9486 | CVH `2.95x` |
| CVTCOLOR | cvtcolor_bgr2gray, header_fastpath | opencv_ui, scalar | unknown | 17 | 0.2005 | OpenCV `4.99x` |
| CVT_COLOR_TWO_PLANE | phase1_public_header | public_header_baseline | unknown | 1 | 0.3845 | OpenCV `2.60x` |
| DEMOSAICING | phase1_public_header | public_header_baseline | unknown | 1 | 0.0675 | OpenCV `14.82x` |
| DILATE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.3907 | OpenCV `2.56x` |
| EQUALIZE_HIST | phase1_public_header | public_header_baseline | unknown | 1 | 0.8877 | OpenCV `1.13x` |
| ERODE | morph_rect3x3 | opencv_ui | unknown | 6 | 0.3835 | OpenCV `2.61x` |
| FILTER2D | cross3_direct | opencv_ui | unknown | 10 | 1.6029 | CVH `1.60x` |
| FIND_CONTOURS | public_header_scalar | public_header_scalar | unknown | 1 | 0.3722 | OpenCV `2.69x` |
| GAUSSIAN | gauss5x5_fixedpoint, gauss5x5_ring_f32 | opencv_ui | unknown | 10 | 1.0314 | CVH `1.03x` |
| GET_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 1.8227 | CVH `1.82x` |
| GET_DERIV_KERNELS | phase1_public_header | public_header_baseline | unknown | 1 | 2.0162 | CVH `2.02x` |
| GET_GABOR_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 1.0019 | CVH `1.00x` |
| GET_GAUSSIAN_KERNEL | phase1_public_header | public_header_baseline | unknown | 1 | 3.2066 | CVH `3.21x` |
| GET_PERSPECTIVE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.6960 | CVH `2.70x` |
| GET_RECT_SUB_PIX | public_header_scalar | public_header_scalar | unknown | 4 | 13.1113 | CVH `13.11x` |
| GET_ROTATION_MATRIX_2D | phase1_public_header | public_header_baseline | unknown | 1 | 1.6522 | CVH `1.65x` |
| GET_ROTATION_MATRIX_2D_ | phase1_public_header | public_header_baseline | unknown | 1 | 1.8593 | CVH `1.86x` |
| GET_STRUCTURING_ELEMENT | phase1_public_header | public_header_baseline | unknown | 1 | 0.7728 | OpenCV `1.29x` |
| INTEGRAL | phase1_public_header | opencv_ui | unknown | 1 | 0.1658 | OpenCV `6.03x` |
| INVERT_AFFINE_TRANSFORM | phase1_public_header | public_header_baseline | unknown | 1 | 2.2568 | CVH `2.26x` |
| IS_CONTOUR_CONVEX | public_header_scalar | public_header_scalar | unknown | 1 | 2.5713 | CVH `2.57x` |
| LAPLACIAN | derivative3_direct | opencv_ui | unknown | 1 | 0.3634 | OpenCV `2.75x` |
| LUT | header_fastpath | header_fastpath | unknown | 6 | 0.5408 | OpenCV `1.85x` |
| MATCH_TEMPLATE | public_header_scalar | public_header_scalar | unknown | 4 | 0.1393 | OpenCV `7.18x` |
| MEDIAN_BLUR | median5_ui_overlap_tail | opencv_ui | unknown | 1 | 0.8352 | OpenCV `1.20x` |
| MOMENTS | public_header_scalar | public_header_scalar | unknown | 1 | 5.1848 | CVH `5.18x` |
| PYR_DOWN | phase1_public_header | opencv_ui | unknown | 1 | 0.7949 | OpenCV `1.26x` |
| PYR_UP | phase1_public_header | opencv_ui | unknown | 1 | 0.4443 | OpenCV `2.25x` |
| REMAP | remap_fixed_contiguous_blocks, remap_float_fixed_blocks | scalar | unknown | 8 | 0.6976 | OpenCV `1.43x` |
| RESIZE | header_fastpath, headers_baseline, resize_linear | opencv_ui, scalar | unknown | 10 | 0.4663 | OpenCV `2.14x` |
| SCHARR | derivative3_direct | opencv_ui | unknown | 1 | 0.1244 | OpenCV `8.04x` |
| SEP_FILTER2D | binomial3_typed | opencv_ui | unknown | 10 | 0.7937 | OpenCV `1.26x` |
| SOBEL | derivative_convolve | opencv_ui, scalar | unknown | 6 | 0.1332 | OpenCV `7.51x` |
| SPATIAL_GRADIENT | spatial_gradient3 | opencv_ui | unknown | 1 | 0.3897 | OpenCV `2.57x` |
| SQR_BOX_FILTER | phase1_public_header | opencv_ui | unknown | 1 | 1.7664 | CVH `1.77x` |
| STACK_BLUR | stack_blur_u8_k5_typed | scalar | unknown | 1 | 1.7984 | CVH `1.80x` |
| THRESHOLD | header_fastpath, headers_baseline | header_fastpath, headers_baseline | unknown | 5 | 1.2036 | CVH `1.20x` |
| THRESHOLD_WITH_MASK | phase1_public_header | public_header_baseline | unknown | 1 | 0.6636 | OpenCV `1.51x` |
| WARP_AFFINE | affine_translation_f32_scanline, affine_translation_u8_fixed_scanline | scalar | unknown | 9 | 1.6139 | CVH `1.61x` |
| WARP_PERSPECTIVE | fixed_coordinate_block | scalar | unknown | 4 | 0.2631 | OpenCV `3.80x` |

## Detailed Results

Every row below records the route actually observed during that case; dispatch and ISA are never inferred from the host architecture.

### `core_mat`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ABSDIFF | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.056300 | 0.047942 | 0.8516 | phase1_representative_case |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.478345 | 0.491938 | 1.0284 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.073912 | 0.063085 | 0.8535 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.071797 | 0.070798 | 0.9861 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.196678 | 0.193049 | 0.9816 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.225563 | 2.194128 | 0.9859 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.186025 | 0.185996 | 0.9998 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.193205 | 0.192954 | 0.9987 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.696081 | 0.707441 | 1.0163 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.104516 | 0.105503 | 1.0094 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.017573 | 0.018259 | 1.0391 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.015926 | 0.015598 | 0.9794 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.047185 | 0.047528 | 1.0073 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.318388 | 0.318417 | 1.0001 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.056745 | 0.055141 | 0.9717 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.048402 | 0.048270 | 0.9973 | correctness=upstream_pass |
| ADD | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.150205 | 0.143954 | 0.9584 | correctness=upstream_pass |
| BITWISE_AND | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.048249 | 0.048598 | 1.0072 | phase1_representative_case |
| BITWISE_NOT | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.031740 | 0.031612 | 0.9960 | phase1_representative_case |
| BITWISE_OR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.047492 | 0.047701 | 1.0044 | phase1_representative_case |
| BITWISE_XOR | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.047968 | 0.047387 | 0.9879 | phase1_representative_case |
| BORDER_INTERPOLATE | reflect101_batch4096 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | S32 | 1 | continuous | micro_batch | 0.008063 | 0.011288 | 1.4000 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| BROADCAST | row_to_image_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.005876 | 0.005001 | 0.8511 | phase1_representative_case |
| CHECK_RANGE | quiet_f32c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | 480x640 | 0.673234 | 0.191422 | 0.2843 | phase1_representative_case |
| CONVERT_FP16 | f32c1_to_fp16 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.031141 | 0.036049 | 1.1576 | phase1_representative_case |
| CONVERT_SCALE_ABS | f32c3_to_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.135259 | 0.085560 | 0.6326 | phase1_representative_case |
| COPY_TO | masked_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.053563 | 0.264157 | 4.9317 | phase1_representative_case |
| COUNT_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.003483 | 0.003394 | 0.9744 | phase1_representative_case |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.497433 | 0.475910 | 0.9567 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.061725 | 0.062486 | 1.0123 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.064089 | 0.064792 | 1.0110 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.195789 | 0.195940 | 1.0008 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.134176 | 2.197244 | 1.0296 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.185775 | 0.185997 | 1.0012 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.196957 | 0.194872 | 0.9894 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.692735 | 0.683424 | 0.9866 | correctness=upstream_pass |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 23.719054 | 0.563360 | 0.0238 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 3.495565 | 0.083548 | 0.0239 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 3.497882 | 0.082893 | 0.0237 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 10.528077 | 0.249125 | 0.0237 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 71.100409 | 1.701648 | 0.0239 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 10.509721 | 0.249291 | 0.0237 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 10.523180 | 0.249467 | 0.0237 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| DIVIDE | mat_mat_continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 31.582672 | 0.753484 | 0.0239 | correctness=upstream_pass;u8_divide_abs_tolerance=1 |
| EXP | bounded_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.193815 | 0.189451 | 0.9775 | phase1_representative_case |
| EXTRACT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.024703 | 0.098907 | 4.0038 | phase1_representative_case |
| FIND_NON_ZERO | all_zero_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011616 | 0.194139 | 16.7136 | phase1_representative_case |
| FIND_NON_ZERO | random_dense_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.413371 | 0.565785 | 1.3687 | phase1_representative_case |
| FIND_NON_ZERO | sparse_tail_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.011642 | 0.194313 | 16.6912 | phase1_representative_case |
| FLIP | horizontal_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.057420 | 0.193099 | 3.3629 | phase1_representative_case |
| FLIP_ND | axis1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.058873 | 0.794246 | 13.4909 | phase1_representative_case |
| GEMM | fp32_nn_end_to_end | gemm_nn | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 128x128x128 | 0.047189 | 0.323125 | 6.8475 | correctness=upstream_pass;shape=square_128;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 256x256x256 | 0.441349 | 2.781806 | 6.3030 | correctness=upstream_pass;shape=square_256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 256x32x256 | 0.046116 | 0.417215 | 9.0471 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 32x512x64 | 0.023657 | 0.161849 | 6.8414 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_end_to_end;iters=10 |
| GEMM | fp32_nn_end_to_end | gemm_nn | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 512x512x512 | 4.284980 | 22.213162 | 5.1840 | correctness=upstream_pass;shape=square_512;component=public_end_to_end;iters=1 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 128x128x128 | 0.051272 | 0.322824 | 6.2962 | correctness=upstream_pass;shape=square_128;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 256x256x256 | 0.463276 | 2.634208 | 5.6860 | correctness=upstream_pass;shape=square_256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 256x32x256 | 0.048088 | 0.417376 | 8.6795 | correctness=upstream_pass;shape=wide_m256_k32_n256;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 32x512x64 | 0.027356 | 0.161607 | 5.9076 | correctness=upstream_pass;shape=skinny_m32_k512_n64;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=10 |
| GEMM | fp32_nn_pack_once | gemm_nn_packed_b | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 512x512x512 | 4.826781 | 21.114864 | 4.3745 | correctness=upstream_pass;shape=square_512;component=public_pack_once;opencv_reuses_B_without_public_pack_handle;iters=1 |
| HAS_NON_ZERO | u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.000029 | 0.000025 | 0.8621 | phase1_representative_case |
| HCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.010812 | 0.010541 | 0.9749 | phase1_representative_case |
| INSERT_CHANNEL | channel1_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038273 | 0.098906 | 2.5842 | phase1_representative_case |
| IN_RANGE | scalar_bounds_u8c3 | phase1_public_header | opencv_ui | unknown | inrange:bounds=scalar;load=opencv_ui;channel_reduce=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 0.734664 | 0.303176 | 0.4127 | phase1_representative_case |
| LOG | positive_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.291121 | 0.221610 | 0.7612 | phase1_representative_case |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.069863 | 0.069748 | 0.9984 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.011037 | 0.009833 | 0.8910 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.009726 | 0.010093 | 1.0377 |  |
| MAT_CLONE | full_copy | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.037576 | 0.033078 | 0.8803 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.207997 | 0.174131 | 0.8372 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.030581 | 0.025850 | 0.8453 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.030741 | 0.030480 | 0.9915 |  |
| MAT_CONVERTTO | CV_8U_to_CV_32F | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.093503 | 0.077352 | 0.8273 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.068673 | 0.068917 | 1.0035 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.008231 | 0.008164 | 0.9918 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.009026 | 0.008095 | 0.8969 |  |
| MAT_COPYTO | continuous_reuse | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.034447 | 0.032280 | 0.9371 |  |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000018 | 0.000003 | 0.1553 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000018 | 0.000003 | 0.1553 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000019 | 0.000003 | 0.1477 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_CREATE | reuse_same_shape | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000018 | 0.000003 | 0.1526 | cvh_ui_uses_cvh_headers;micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.000044 | 0.000017 | 0.3927 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.000044 | 0.000017 | 0.3908 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.000045 | 0.000018 | 0.3929 | micro_iters_x1000 |
| MAT_RESHAPE | to_column_view | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.000044 | 0.000017 | 0.3913 | micro_iters_x1000 |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.037067 | 0.045090 | 1.2164 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.006132 | 0.008374 | 1.3655 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.004999 | 0.008429 | 1.6860 |  |
| MAT_SETTO | scalar_all | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.017321 | 0.020198 | 1.1661 |  |
| MAX | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.047403 | 0.047557 | 1.0032 | phase1_representative_case |
| MEAN | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.642017 | 0.287819 | 0.4483 | phase1_representative_case |
| MEAN_STD_DEV | f32c3 | phase1_public_header | opencv_ui | unknown | mean_stddev:load=opencv_ui;merge=chan_long_double | CV_32F | 3 | continuous | 480x640 | 1.523238 | 0.204165 | 0.1340 | phase1_representative_case |
| MIN | mat_mat_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.048414 | 0.047394 | 0.9789 | phase1_representative_case |
| MIN_MAX_IDX | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039413 | 0.037049 | 0.9400 | phase1_representative_case |
| MIN_MAX_LOC | f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.039395 | 0.036970 | 0.9384 | phase1_representative_case |
| MIX_CHANNELS | reverse_u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.038010 | 0.297749 | 7.8335 | phase1_representative_case |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.501232 | 0.484714 | 0.9670 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.061795 | 0.062508 | 1.0115 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.063237 | 0.063428 | 1.0030 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.194131 | 0.192469 | 0.9914 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.190220 | 2.201916 | 1.0053 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.185347 | 0.185336 | 0.9999 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.194996 | 0.192173 | 0.9855 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.680607 | 0.692584 | 1.0176 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.182484 | 0.182908 | 1.0023 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.027409 | 0.027100 | 0.9887 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.027364 | 0.027079 | 0.9896 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.080924 | 0.080793 | 0.9984 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.558294 | 0.553795 | 0.9919 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.081814 | 0.081533 | 0.9966 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.080921 | 0.081265 | 1.0042 | correctness=upstream_pass |
| MULTIPLY | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.244790 | 0.243889 | 0.9963 | correctness=upstream_pass |
| NORM | inf_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.082946 | 0.042244 | 0.5093 | phase1_representative_case |
| NORM | inf_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.025561 | 0.021319 | 0.8340 | phase1_representative_case |
| NORM | l1_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.084688 | 0.040617 | 0.4796 | phase1_representative_case |
| NORM | l1_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.047557 | 0.036011 | 0.7572 | phase1_representative_case |
| NORM | l2_diff_zero_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=diff;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.083607 | 0.047377 | 0.5667 | phase1_representative_case |
| NORM | l2_single_f32c1 | phase1_public_header | opencv_ui | unknown | norm:input=single;load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.048156 | 0.044811 | 0.9305 | phase1_representative_case |
| NORMALIZE | inf_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.108135 | 0.077806 | 0.7195 | phase1_representative_case |
| NORMALIZE | l1_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.128848 | 0.080547 | 0.6251 | phase1_representative_case |
| NORMALIZE | l2_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.129318 | 0.089110 | 0.6891 | phase1_representative_case |
| NORMALIZE | minmax_f32c1 | phase1_public_header | opencv_ui | unknown | normalize:reduce_or_apply=opencv_ui;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.119425 | 0.080209 | 0.6716 | phase1_representative_case |
| PATCH_NANS | one_nan_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.029733 | 0.036041 | 1.2121 | phase1_representative_case |
| PERSPECTIVE_TRANSFORM | F32_C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.063348 | 0.061859 | 0.9765 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| POW | power_1_75_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.616015 | 0.524537 | 0.8515 | phase1_representative_case |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 4.053083 | 0.676819 | 0.1670 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDN | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 4.663490 | 0.692551 | 0.1485 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | roi | 320x240 | 0.200437 | 0.046020 | 0.2296 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 320x240 | 1.545640 | 0.331342 | 0.2144 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| RANDU | C3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 320x240 | 0.572776 | 0.431516 | 0.7534 | phase2_p0_representative_case;correctness=upstream_pass;random_streams=independent;shape_and_range=aligned;engine=xorshift64star;distributions=hoisted;channels=unrolled;rows=typed |
| REDUCE | axis0_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.096217 | 0.025622 | 0.2663 | phase1_representative_case |
| REDUCE | axis0_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.073129 | 0.022631 | 0.3095 | phase1_representative_case |
| REDUCE | axis0_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.065573 | 0.022886 | 0.3490 | phase1_representative_case |
| REDUCE | axis0_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.110705 | 0.021941 | 0.1982 | phase1_representative_case |
| REDUCE | axis0_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.096816 | 0.027135 | 0.2803 | phase1_representative_case |
| REDUCE | axis1_avg_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.057317 | 0.021518 | 0.3754 | phase1_representative_case |
| REDUCE | axis1_max_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.038479 | 0.937812 | 24.3722 | phase1_representative_case |
| REDUCE | axis1_min_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.038803 | 0.939346 | 24.2079 | phase1_representative_case |
| REDUCE | axis1_sum2_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.066876 | 1.217323 | 18.2028 | phase1_representative_case |
| REDUCE | axis1_sum_f32c1 | phase1_public_header | opencv_ui | unknown | reduce:load=opencv_ui;merge=long_double;tail=scalar | CV_32F | 1 | continuous | 480x640 | 0.055053 | 0.021492 | 0.3904 | phase1_representative_case |
| REDUCE_ARG_MAX | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.230702 | 0.365141 | 1.5827 | phase1_representative_case |
| REDUCE_ARG_MIN | axis0_f32c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.229072 | 0.345148 | 1.5067 | phase1_representative_case |
| REPEAT | two_by_two_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.008328 | 0.007269 | 0.8728 | phase1_representative_case |
| ROTATE | clockwise90_u8c3 | phase1_public_header | opencv_ui | unknown | rotate90_cw:transpose=scalar;flip=opencv_ui;temporary=full | CV_8U | 3 | continuous | 480x640 | 0.945033 | 0.373406 | 0.3951 | phase1_representative_case |
| SCALE_ADD | f32c3 | phase1_public_header | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.353693 | 0.191917 | 0.5426 | phase1_representative_case |
| SQRT | positive_f32c1 | phase1_public_header | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.479022 | 0.059937 | 0.1251 | phase1_representative_case |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 0.500894 | 0.497137 | 0.9925 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.062671 | 0.062410 | 0.9958 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.064409 | 0.064558 | 1.0023 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.192970 | 0.192517 | 0.9977 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 1080x1920 | 2.138403 | 2.181834 | 1.0203 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 479x641 | 0.185324 | 0.185706 | 1.0021 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.192499 | 0.191151 | 0.9930 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 720x1280 | 0.696954 | 0.693224 | 0.9946 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.104397 | 0.105250 | 1.0082 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.019151 | 0.017347 | 0.9058 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.015817 | 0.015462 | 0.9776 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.047386 | 0.047704 | 1.0067 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 0.321212 | 0.315306 | 0.9816 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.048179 | 0.049992 | 1.0376 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.046983 | 0.047640 | 1.0140 | correctness=upstream_pass |
| SUBTRACT | mat_mat_continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.142936 | 0.142976 | 1.0003 | correctness=upstream_pass |
| SUM | f32c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.641755 | 0.287504 | 0.4480 | phase1_representative_case |
| SWAP | mat_headers | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000003 | 0.000010 | 3.2733 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| TRANSFORM | F32_C3_TO_C4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 16384x1 | 0.044566 | 0.113218 | 2.5405 | phase2_p0_representative_case;correctness=upstream_pass;coefficients=prepacked;channels=specialized;span=continuous |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 1080x1920 | 1.300436 | 1.237129 | 0.9513 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 479x641 | 0.083807 | 0.081563 | 0.9732 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.116508 | 0.116832 | 1.0028 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 720x1280 | 0.399837 | 0.388568 | 0.9718 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 1080x1920 | 9.291981 | 3.307640 | 0.3560 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 479x641 | 0.875517 | 0.209370 | 0.2391 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.861316 | 0.231126 | 0.2683 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_32F | 3 | continuous | 720x1280 | 3.311390 | 0.953025 | 0.2878 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.152916 | 0.152593 | 0.9979 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.028825 | 0.028380 | 0.9846 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.020138 | 0.018804 | 0.9338 | correctness=upstream_pass |
| TRANSPOSE | continuous | opencv_ui | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.066845 | 0.065482 | 0.9796 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 10.111364 | 1.301815 | 0.1287 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.854531 | 0.181757 | 0.2127 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.862613 | 0.181855 | 0.2108 | correctness=upstream_pass |
| TRANSPOSE | continuous | scalar | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 2.587443 | 0.564334 | 0.2181 | correctness=upstream_pass |
| VCONCAT | two_halves_u8c1 | phase1_public_header | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.008769 | 0.008856 | 1.0099 | phase1_representative_case |

### `imgproc`

| Op | Variant | CVH algorithm | CVH dispatch | Observed ISA | Kernel route | Depth | Ch | Layout | Shape | CVH ms | OpenCV ms | OpenCV/CVH | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACCUMULATE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.059230 | 0.036933 | 0.6236 | phase1_representative_case |
| ACCUMULATE_PRODUCT | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.082244 | 0.045981 | 0.5591 | phase1_representative_case |
| ACCUMULATE_SQUARE | u8c1_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.058063 | 0.035586 | 0.6129 | phase1_representative_case |
| ACCUMULATE_WEIGHTED | alpha0_1_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.059318 | 0.041293 | 0.6961 | phase1_representative_case |
| ADAPTIVE_THRESHOLD | mean11_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 1.610381 | 0.442973 | 0.2751 | phase1_representative_case |
| APPLY_COLOR_MAP | jet_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 8.528548 | 0.462572 | 0.0542 | phase1_representative_case |
| APPROX_POLY_DP | EPS_1_CLOSED | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 2.043778 | 2.489709 | 1.2182 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| ARC_LENGTH | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.045108 | 0.025470 | 0.5646 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BILATERAL_FILTER | d5_u8c1 | bilateral_u8_c1_padded | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 6.122923 | 2.340505 | 0.3823 | phase1_representative_case |
| BLEND_LINEAR | u8c3_f32_weights | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 3 | continuous | 480x640 | 3.757655 | 0.967018 | 0.2573 | phase1_representative_case |
| BOUNDING_RECT | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.003558 | 0.009454 | 2.6573 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 1.251261 | 0.582510 | 0.4655 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.196595 | 0.091441 | 0.4651 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.195592 | 0.089094 | 0.4555 |  |
| BOX_FILTER | 3x3_replicate | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.560065 | 0.264773 | 0.4728 |  |
| BOX_FILTER | 3x3_replicate_f32c1 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.112179 | 0.177665 | 1.5838 |  |
| BOX_FILTER | 3x3_replicate_f32c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.338827 | 0.517040 | 1.5260 |  |
| BOX_FILTER | 3x3_replicate_f32c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.423836 | 0.678864 | 1.6017 |  |
| BOX_FILTER | 3x3_replicate_u8c3 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.577119 | 0.257529 | 0.4462 |  |
| BOX_FILTER | 3x3_replicate_u8c3_roi | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.620372 | 0.257898 | 0.4157 |  |
| BOX_FILTER | 3x3_replicate_u8c4 | box3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.745111 | 0.343697 | 0.4613 |  |
| BUILD_PYRAMID | levels3_u8c1 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.071130 | 0.078789 | 1.1077 | phase1_representative_case |
| CALC_HIST | U8C1_256 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 320x240 | 0.089833 | 0.026879 | 0.2992 | phase2_p0_representative_case;correctness=upstream_pass;method=split;rows=typed;accumulator=local |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 51.469536 | 36.726668 | 0.7136 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 7.551361 | 5.423099 | 0.7182 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 7.564816 | 5.419198 | 0.7164 |  |
| CANNY | aperture3_l1 | canny_fused_gradient_ring_nms | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 22.627463 | 16.214234 | 0.7166 |  |
| COMPARE_HIST | METHOD_0 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000349 | 0.000243 | 0.6958 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000380 | 0.000266 | 0.6995 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_2 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000265 | 0.000139 | 0.5248 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| COMPARE_HIST | METHOD_3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 256 bins | 0.000987 | 0.000445 | 0.4506 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;method=split;rows=typed;accumulator=local |
| CONNECTED_COMPONENTS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.151911 | 0.065105 | 0.4286 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONNECTED_COMPONENTS_WITH_STATS | SPARSE_8 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.401875 | 0.457339 | 1.1380 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| CONTOUR_AREA | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.018041 | 0.017935 | 0.9941 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| CONVERT_MAPS | f32_pair_to_fixed | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 2 | continuous | 480x640 | 0.251236 | 0.191954 | 0.7640 | phase1_representative_case |
| CONVEX_HULL | CCW_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.297995 | 0.216585 | 0.7268 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 0.085898 | 0.071687 | 0.8346 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.024668 | 0.009996 | 0.4052 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.024807 | 0.010388 | 0.4188 |  |
| COPY_MAKE_BORDER | 2px_replicate | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.047805 | 0.037660 | 0.7878 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c1 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 1 | continuous | 480x640 | 0.063911 | 0.046246 | 0.7236 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | continuous | 480x640 | 0.140479 | 0.128070 | 0.9117 |  |
| COPY_MAKE_BORDER | 2px_replicate_f32c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 4 | continuous | 480x640 | 0.185811 | 0.171233 | 0.9215 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.052463 | 0.041527 | 0.7915 |  |
| COPY_MAKE_BORDER | 2px_replicate_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.064694 | 0.044064 | 0.6811 |  |
| CREATE_HANNING_WINDOW | 64x64_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.001054 | 0.003108 | 2.9486 | phase1_representative_case |
| CVTCOLOR | BGR2BGRA_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.528427 | 0.043720 | 0.0827 |  |
| CVTCOLOR | BGR2GRAY_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.217882 | 0.096042 | 0.4408 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 1080x1920 | 1.198079 | 0.801071 | 0.6686 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 479x641 | 0.176559 | 0.124761 | 0.7066 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.177612 | 0.118812 | 0.6689 |  |
| CVTCOLOR | BGR2GRAY_u8 | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 720x1280 | 0.530792 | 0.355386 | 0.6695 |  |
| CVTCOLOR | BGR2GRAY_u8_roi | cvtcolor_bgr2gray | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.176539 | 0.125435 | 0.7105 |  |
| CVTCOLOR | BGR2I420_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv420_i420 | 480x640 | 1.637206 | 0.179980 | 0.1099 |  |
| CVTCOLOR | BGR2RGB_f32 | header_fastpath | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.161193 | 0.126220 | 0.7830 |  |
| CVTCOLOR | BGR2RGB_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.249232 | 0.038358 | 0.1539 |  |
| CVTCOLOR | BGR2YUV_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 3.255942 | 0.249902 | 0.0768 |  |
| CVTCOLOR | BGR2YUY2_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv422_yuy2 | 480x640 | 1.042379 | 0.577095 | 0.5536 |  |
| CVTCOLOR | BGRA2GRAY_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.563264 | 0.122177 | 0.2169 |  |
| CVTCOLOR | I420_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_i420 | 480x640 | 5.940032 | 0.167686 | 0.0282 |  |
| CVTCOLOR | NV12_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 1 | yuv420_nv12 | 480x640 | 3.684802 | 0.167253 | 0.0454 |  |
| CVTCOLOR | YUV2BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | yuv444_interleaved | 480x640 | 7.605710 | 0.221340 | 0.0291 |  |
| CVTCOLOR | YUY2_TO_BGR_u8 | header_fastpath | scalar | unknown | scalar | CV_8U | 2 | yuv422_yuy2 | 480x640 | 3.551783 | 0.194288 | 0.0547 |  |
| CVT_COLOR_TWO_PLANE | nv12_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.435136 | 0.167326 | 0.3845 | phase1_representative_case |
| DEMOSAICING | bayer_bg_to_bgr | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 2.176142 | 0.146830 | 0.0675 | phase1_representative_case |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.456463 | 0.178646 | 0.3914 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.099940 | 0.039257 | 0.3928 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.094786 | 0.035850 | 0.3782 |  |
| DILATE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.227822 | 0.087377 | 0.3835 |  |
| DILATE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.220331 | 0.083853 | 0.3806 |  |
| DILATE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.255944 | 0.107322 | 0.4193 |  |
| EQUALIZE_HIST | u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.240380 | 0.213380 | 0.8877 | phase1_representative_case |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.464743 | 0.178940 | 0.3850 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.100997 | 0.039153 | 0.3877 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.096256 | 0.035722 | 0.3711 |  |
| ERODE | 3x3_replicate | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.229756 | 0.087444 | 0.3806 |  |
| ERODE | 3x3_replicate_u8c3 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.224901 | 0.083722 | 0.3723 |  |
| ERODE | 3x3_replicate_u8c4 | morph_rect3x3 | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.257314 | 0.104240 | 0.4051 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.523715 | 1.146355 | 2.1889 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.098690 | 0.177082 | 1.7943 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.097910 | 0.174746 | 1.7848 |  |
| FILTER2D | 3x3_replicate | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.246461 | 0.515139 | 2.0901 |  |
| FILTER2D | 3x3_replicate_f32c1 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.112571 | 0.105779 | 0.9397 |  |
| FILTER2D | 3x3_replicate_f32c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.353800 | 0.309814 | 0.8757 |  |
| FILTER2D | 3x3_replicate_f32c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.378828 | 0.396072 | 1.0455 |  |
| FILTER2D | 3x3_replicate_u8c3 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.248973 | 0.510562 | 2.0507 |  |
| FILTER2D | 3x3_replicate_u8c3_roi | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.249410 | 0.513817 | 2.0601 |  |
| FILTER2D | 3x3_replicate_u8c4 | cross3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.322930 | 0.678939 | 2.1024 |  |
| FIND_CONTOURS | RETR_LIST_SIMPLE | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240 | 0.229228 | 0.085326 | 0.3722 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.897153 | 0.924214 | 1.0302 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.152878 | 0.179952 | 1.1771 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.146788 | 0.169467 | 1.1545 |  |
| GAUSSIAN | 5x5_replicate | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.400945 | 0.434956 | 1.0848 |  |
| GAUSSIAN | 5x5_replicate_f32c1 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.177055 | 0.162045 | 0.9152 |  |
| GAUSSIAN | 5x5_replicate_f32c3 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.518724 | 0.480305 | 0.9259 |  |
| GAUSSIAN | 5x5_replicate_f32c4 | gauss5x5_ring_f32 | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.630449 | 0.602167 | 0.9551 |  |
| GAUSSIAN | 5x5_replicate_u8c3 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.411707 | 0.408906 | 0.9932 |  |
| GAUSSIAN | 5x5_replicate_u8c3_roi | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.459324 | 0.521817 | 1.1361 |  |
| GAUSSIAN | 5x5_replicate_u8c4 | gauss5x5_fixedpoint | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.537436 | 0.527921 | 0.9823 |  |
| GET_AFFINE_TRANSFORM | three_points | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000236 | 0.000429 | 1.8227 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_DERIV_KERNELS | dx1_ksize5_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000106 | 0.000214 | 2.0162 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GABOR_KERNEL | 15x15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.003372 | 0.003378 | 1.0019 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_GAUSSIAN_KERNEL | ksize15_f32 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000501 | 0.001606 | 3.2066 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_PERSPECTIVE_TRANSFORM | four_points_lu | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000415 | 0.001119 | 2.6960 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 1080x1920 | 0.218788 | 3.298744 | 15.0774 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 479x641 | 0.039790 | 0.484275 | 12.1707 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 480x640 | 0.038654 | 0.493300 | 12.7619 | no qualified SIMD fast path |
| GET_RECT_SUB_PIX | full_frame_u8c3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 3 | continuous | 720x1280 | 0.116501 | 1.470116 | 12.6189 | no qualified SIMD fast path |
| GET_ROTATION_MATRIX_2D | point_angle_scale | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_32F | 1 | continuous | micro_batch | 0.000079 | 0.000130 | 1.6522 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_ROTATION_MATRIX_2D_ | matx23d | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000010 | 0.000019 | 1.8593 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| GET_STRUCTURING_ELEMENT | ellipse7x7 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | micro_batch | 0.000179 | 0.000138 | 0.7728 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| INTEGRAL | u8c1_to_s32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.611587 | 0.101380 | 0.1658 | phase1_representative_case |
| INVERT_AFFINE_TRANSFORM | f64_2x3 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_64F | 1 | continuous | micro_batch | 0.000061 | 0.000137 | 2.2568 | phase1_representative_case;micro_warmup=2;micro_iterations=100;micro_repeats=3 |
| IS_CONTOUR_CONVEX | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.000010 | 0.000025 | 2.5713 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| LAPLACIAN | ksize3_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.655657 | 0.238280 | 0.3634 | phase1_representative_case |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 1080x1920 | 1.404295 | 0.770319 | 0.5485 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 479x641 | 0.215435 | 0.113782 | 0.5282 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 480x640 | 0.213907 | 0.114076 | 0.5333 |  |
| LUT | invert_u8 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 1 | continuous | 720x1280 | 0.628942 | 0.341552 | 0.5431 |  |
| LUT | invert_u8c3 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 3 | continuous | 480x640 | 0.627363 | 0.340429 | 0.5426 |  |
| LUT | invert_u8c4 | header_fastpath | header_fastpath | unknown | header_fastpath | CV_8U | 4 | continuous | 480x640 | 0.831591 | 0.456893 | 0.5494 |  |
| MATCH_TEMPLATE | METHOD_0 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.536384 | 2.258775 | 0.1366 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_1 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.737874 | 2.433844 | 0.1454 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_2 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.182561 | 2.018621 | 0.1247 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MATCH_TEMPLATE | METHOD_3 | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_8U | 1 | continuous | 320x240/16x16 | 16.526077 | 2.512612 | 0.1520 | phase2_p0_representative_case;correctness=upstream_pass;no_ui_fastpath |
| MEDIAN_BLUR | ksize5_u8c1 | median5_ui_overlap_tail | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.457546 | 0.382121 | 0.8352 | phase1_representative_case |
| MOMENTS | S32_POINTS | public_header_scalar | public_header_scalar | unknown | public_header_scalar | CV_32S | 2 | vector | 16384 points | 0.015278 | 0.079215 | 5.1848 | phase2_p0_representative_case;correctness=upstream_pass;micro_warmup=2;micro_iterations=100;micro_repeats=3;no_ui_fastpath |
| PYR_DOWN | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.520363 | 0.413657 | 0.7949 | phase1_representative_case |
| PYR_UP | u8c3 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.851052 | 0.378161 | 0.4443 | phase1_representative_case |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 6.536067 | 8.229795 | 1.2591 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 0.862128 | 1.206905 | 1.3999 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.339085 | 1.146199 | 0.8560 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | fixed_linear_u8c3 | remap_fixed_contiguous_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 3.253930 | 3.446382 | 1.0591 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 18.996783 | 8.567740 | 0.4510 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 2.684174 | 1.247067 | 0.4646 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 3.114266 | 1.227941 | 0.3943 | Shared fixed coordinate block and U8 bilinear sampling path |
| REMAP | float_linear_u8c3 | remap_float_fixed_blocks | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 8.629255 | 3.667688 | 0.4250 | Shared fixed coordinate block and U8 bilinear sampling path |
| RESIZE | linear_0.75_f32c1 | headers_baseline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 0.242785 | 0.186812 | 0.7695 |  |
| RESIZE | linear_0.75_f32c3 | headers_baseline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 0.861367 | 0.472562 | 0.5486 |  |
| RESIZE | linear_0.75_u8c3 | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | continuous | 480x640 | 1.367471 | 0.322231 | 0.2356 |  |
| RESIZE | linear_0.75_u8c3_roi | header_fastpath | scalar | unknown | resize_linear_u8c3:map=fixed_q11;layout=flat_c3;interpolate=fixed11_scalar;store=scalar;tail=scalar | CV_8U | 3 | roi | 479x641 | 1.646740 | 0.323800 | 0.1966 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.694783 | 0.328898 | 0.4734 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.100414 | 0.054349 | 0.5413 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.099954 | 0.051228 | 0.5125 |  |
| RESIZE | linear_half_u8c1 | resize_linear | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.300174 | 0.145188 | 0.4837 |  |
| RESIZE | nearest_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.295614 | 0.184246 | 0.6233 |  |
| RESIZE | nearest_exact_0.75_u8c3 | header_fastpath | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.294864 | 0.184995 | 0.6274 |  |
| SCHARR | dx1_u8_to_f32 | derivative3_direct | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.753905 | 0.093782 | 0.1244 | phase1_representative_case |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 0.908493 | 0.798543 | 0.8790 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.151838 | 0.133890 | 0.8818 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.149640 | 0.130097 | 0.8694 |  |
| SEP_FILTER2D | 3x3_replicate | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 0.406602 | 0.363448 | 0.8939 |  |
| SEP_FILTER2D | 3x3_replicate_f32c1 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 1 | continuous | 480x640 | 0.180572 | 0.110660 | 0.6128 |  |
| SEP_FILTER2D | 3x3_replicate_f32c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 3 | continuous | 480x640 | 0.514835 | 0.309042 | 0.6003 |  |
| SEP_FILTER2D | 3x3_replicate_f32c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_32F | 4 | continuous | 480x640 | 0.653006 | 0.447035 | 0.6846 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | continuous | 480x640 | 0.418071 | 0.358123 | 0.8566 |  |
| SEP_FILTER2D | 3x3_replicate_u8c3_roi | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 3 | roi | 479x641 | 0.415902 | 0.368080 | 0.8850 |  |
| SEP_FILTER2D | 3x3_replicate_u8c4 | binomial3_typed | opencv_ui | unknown | opencv_ui | CV_8U | 4 | continuous | 480x640 | 0.546253 | 0.471408 | 0.8630 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 1080x1920 | 4.886544 | 0.611619 | 0.1252 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 479x641 | 0.750615 | 0.096358 | 0.1284 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.749272 | 0.093303 | 0.1245 |  |
| SOBEL | dx1_ksize3_replicate | derivative_convolve | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 720x1280 | 2.195780 | 0.265451 | 0.1209 |  |
| SOBEL | dx1_ksize3_replicate_u8c3 | derivative_convolve | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 1.958574 | 0.266521 | 0.1361 |  |
| SOBEL | dx1_ksize3_replicate_u8c4 | derivative_convolve | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 2.344875 | 0.398451 | 0.1699 |  |
| SPATIAL_GRADIENT | ksize3_u8_to_s16 | spatial_gradient3 | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.267187 | 0.104134 | 0.3897 | phase1_representative_case |
| SQR_BOX_FILTER | 3x3_u8_to_f32 | phase1_public_header | opencv_ui | unknown | opencv_ui | CV_8U | 1 | continuous | 480x640 | 0.192574 | 0.340164 | 1.7664 | phase1_representative_case |
| STACK_BLUR | 5x5_u8c1 | stack_blur_u8_k5_typed | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.204682 | 0.368107 | 1.7984 | phase1_representative_case |
| THRESHOLD | binary_f32c3_roi | header_fastpath | header_fastpath | unknown | header_fastpath | CV_32F | 3 | roi | 479x641 | 0.130743 | 0.124567 | 0.9528 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 1080x1920 | 0.069454 | 0.083250 | 1.1986 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 479x641 | 0.008673 | 0.012730 | 1.4677 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 480x640 | 0.009268 | 0.012363 | 1.3339 |  |
| THRESHOLD | binary_u8 | headers_baseline | headers_baseline | unknown | headers_baseline | CV_8U | 1 | continuous | 720x1280 | 0.035986 | 0.040657 | 1.1298 |  |
| THRESHOLD_WITH_MASK | binary_masked_u8c1 | phase1_public_header | public_header_baseline | unknown | public_header_baseline | CV_8U | 1 | continuous | 480x640 | 0.880159 | 0.584114 | 0.6636 | phase1_representative_case |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 1080x1920 | 1.280053 | 5.535684 | 4.3246 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 479x641 | 0.222122 | 0.845021 | 3.8043 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 480x640 | 0.222839 | 0.823616 | 3.6960 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 1 | continuous | 720x1280 | 0.596530 | 2.459699 | 4.1233 | U8 linear path uses fixed coordinate blocks and shared sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c1 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 1 | continuous | 480x640 | 3.025353 | 1.240038 | 0.4099 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c3 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 3 | continuous | 480x640 | 3.632765 | 1.615088 | 0.4446 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_f32c4 | affine_translation_f32_scanline | scalar | unknown | scalar | CV_32F | 4 | continuous | 480x640 | 3.978481 | 2.249601 | 0.5654 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c3 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 0.583875 | 1.204358 | 2.0627 | Translation scanline separates border and contiguous interior sampling |
| WARP_AFFINE | linear_inverse_replicate_u8c4 | affine_translation_u8_fixed_scanline | scalar | unknown | scalar | CV_8U | 4 | continuous | 480x640 | 0.747297 | 1.041900 | 1.3942 | Translation scanline separates border and contiguous interior sampling |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 1080x1920 | 54.499891 | 14.858547 | 0.2726 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 479x641 | 8.017545 | 2.116077 | 0.2639 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 480x640 | 8.006205 | 2.062165 | 0.2576 | Shared fixed coordinate block and U8 bilinear sampling path |
| WARP_PERSPECTIVE | projective_linear_u8c3 | fixed_coordinate_block | scalar | unknown | scalar | CV_8U | 3 | continuous | 720x1280 | 24.041147 | 6.214503 | 0.2585 | Shared fixed coordinate block and U8 bilinear sampling path |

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
