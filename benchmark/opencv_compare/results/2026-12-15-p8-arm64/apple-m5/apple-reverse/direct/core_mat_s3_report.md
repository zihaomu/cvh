# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s3_baseline.csv`
- Current CSV: `core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `21`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0320`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000094 | 0.000127 | 0.7402 | 35.11% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=CONVERT_SCALE_ABS, variant=alpha_1_25_beta_3, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000579 | 0.000713 | 0.8121 | 23.14% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000119 | 0.000144 | 0.8264 | 21.01% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000140 | 0.000169 | 0.8284 | 20.71% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000104 | 0.000123 | 0.8455 | 18.27% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000140 | 0.000165 | 0.8485 | 17.86% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009852 | 0.011477 | 0.8584 | 16.49% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.039269 | 0.045600 | 0.8612 | 16.12% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009967 | 0.011535 | 0.8641 | 15.73% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000129 | 0.000148 | 0.8716 | 14.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.039640 | 0.045360 | 0.8739 | 14.43% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.063290 | 0.070304 | 0.9002 | 11.08% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.918760 | 1.019344 | 0.9013 | 10.95% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.063854 | 0.070444 | 0.9065 | 10.32% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000021 | 0.000023 | 0.9130 | 9.52% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000021 | 0.000023 | 0.9130 | 9.52% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000165 | 0.000179 | 0.9218 | 8.48% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000131 | 0.000142 | 0.9225 | 8.40% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000185 | 0.000200 | 0.9250 | 8.11% |
