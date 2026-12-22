# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_s5_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `129 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `129 / 716`
- Geomean speedup: `0.9976`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=packed_b | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=packed_b | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | neon | sme |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.013075 | 0.021463 | 0.6092 | 64.15% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000106 | 0.000165 | 0.6424 | 55.66% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000069 | 0.000102 | 0.6765 | 47.83% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.028725 | 0.040477 | 0.7097 | 40.91% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.394937 | 0.540460 | 0.7307 | 36.85% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000127 | 0.000173 | 0.7341 | 36.22% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000158 | 0.000210 | 0.7524 | 32.91% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000025 | 0.000033 | 0.7576 | 32.00% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000019 | 0.000025 | 0.7600 | 31.58% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000019 | 0.000025 | 0.7600 | 31.58% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000058 | 0.000075 | 0.7733 | 29.31% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000131 | 0.000167 | 0.7844 | 27.48% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000100 | 0.000127 | 0.7874 | 27.00% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000223 | 0.000283 | 0.7880 | 26.91% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.002419 | 0.003063 | 0.7897 | 26.62% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000117 | 0.000148 | 0.7905 | 26.50% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.202231 | 0.255579 | 0.7913 | 26.38% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000050 | 0.000063 | 0.7937 | 26.00% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000050 | 0.000063 | 0.7937 | 26.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
