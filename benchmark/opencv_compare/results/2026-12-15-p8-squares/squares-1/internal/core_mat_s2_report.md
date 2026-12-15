# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `33`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0389`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000041 | 0.000064 | 0.6406 | 56.10% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000114 | 0.000166 | 0.6867 | 45.61% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000058 | 0.000082 | 0.7073 | 41.38% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000071 | 0.000100 | 0.7100 | 40.85% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000070 | 0.000098 | 0.7143 | 40.00% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012687 | 0.016321 | 0.7773 | 28.64% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.084775 | 0.105615 | 0.8027 | 24.58% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.062223 | 1.287528 | 0.8250 | 21.21% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.026401 | 0.031974 | 0.8257 | 21.11% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 7.932220 | 9.444323 | 0.8399 | 19.06% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.017140 | 0.020173 | 0.8497 | 17.70% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.025389 | 0.029506 | 0.8605 | 16.22% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.671021 | 1.923389 | 0.8688 | 15.10% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.017578 | 0.020197 | 0.8703 | 14.90% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.007244 | 0.008202 | 0.8832 | 13.22% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.008472 | 0.009591 | 0.8833 | 13.21% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.009716 | 0.010942 | 0.8880 | 12.62% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.022666 | 0.025491 | 0.8892 | 12.46% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.050171 | 0.056380 | 0.8899 | 12.38% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.423080 | 0.474956 | 0.8908 | 12.26% |
