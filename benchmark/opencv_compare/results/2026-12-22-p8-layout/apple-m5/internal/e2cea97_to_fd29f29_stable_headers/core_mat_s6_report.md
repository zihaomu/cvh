# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_s6_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `44 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `44 / 716`
- Geomean speedup: `1.0221`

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
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000087 | 0.000117 | 0.7436 | 34.48% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000054 | 0.000069 | 0.7826 | 27.78% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.076702 | 0.097435 | 0.7872 | 27.03% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000067 | 0.000085 | 0.7882 | 26.87% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000040 | 0.000050 | 0.8000 | 25.00% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000054 | 0.000067 | 0.8060 | 24.07% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010206 | 0.012608 | 0.8095 | 23.54% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.019025 | 0.023292 | 0.8168 | 22.43% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.194415 | 0.236892 | 0.8207 | 21.85% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000060 | 0.000073 | 0.8219 | 21.67% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000067 | 0.000081 | 0.8272 | 20.90% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.019446 | 0.023463 | 0.8288 | 20.66% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.002415 | 0.002913 | 0.8290 | 20.62% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000042 | 0.000050 | 0.8400 | 19.05% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.257352 | 0.303498 | 0.8480 | 17.93% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000125 | 0.000146 | 0.8562 | 16.80% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.197390 | 0.228485 | 0.8639 | 15.75% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010569 | 0.012073 | 0.8754 | 14.23% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.029167 | 0.033252 | 0.8772 | 14.01% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000075 | 0.000085 | 0.8824 | 13.33% |
