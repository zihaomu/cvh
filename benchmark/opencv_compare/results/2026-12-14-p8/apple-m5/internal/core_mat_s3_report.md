# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-evidence/internal/5aded64_to_4d65a69_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-p8-evidence/internal/5aded64_to_4d65a69_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `145`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9693`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009346 | 0.041327 | 0.2261 | 342.19% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009404 | 0.021508 | 0.4372 | 128.71% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009542 | 0.018350 | 0.5200 | 92.31% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000077 | 0.000142 | 0.5423 | 84.42% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000079 | 0.000142 | 0.5563 | 79.75% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000063 | 0.000108 | 0.5833 | 71.43% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.065388 | 0.111175 | 0.5882 | 70.02% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000065 | 0.000110 | 0.5909 | 69.23% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038081 | 0.063135 | 0.6032 | 65.79% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000029 | 0.000046 | 0.6304 | 58.62% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000029 | 0.000046 | 0.6304 | 58.62% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.037665 | 0.059388 | 0.6342 | 57.67% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009381 | 0.012656 | 0.7412 | 34.91% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.526138 | 0.683190 | 0.7701 | 29.85% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000098 | 0.000123 | 0.7967 | 25.51% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000040 | 0.000050 | 0.8000 | 25.00% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.187177 | 0.232987 | 0.8034 | 24.47% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 1.488633 | 1.830619 | 0.8132 | 22.97% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.050204 | 0.060852 | 0.8250 | 21.21% |
