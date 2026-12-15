# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s3_baseline.csv`
- Current CSV: `core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `238`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9112`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.309508 | 1.697619 | 0.1823 | 448.49% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010217 | 0.052894 | 0.1932 | 417.71% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009983 | 0.050821 | 0.1964 | 409.08% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010285 | 0.051542 | 0.1995 | 401.14% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010258 | 0.049960 | 0.2053 | 387.03% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010269 | 0.049621 | 0.2069 | 383.21% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.019685 | 0.078827 | 0.2497 | 300.44% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010504 | 0.041431 | 0.2535 | 294.43% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012415 | 0.048092 | 0.2582 | 287.37% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010892 | 0.042031 | 0.2591 | 285.89% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.067504 | 0.254023 | 0.2657 | 276.31% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000075 | 0.000281 | 0.2669 | 274.67% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000552 | 0.002056 | 0.2685 | 272.46% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.012050 | 0.044406 | 0.2714 | 268.51% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.003735 | 0.013183 | 0.2833 | 252.96% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.001054 | 0.003571 | 0.2952 | 238.80% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.039121 | 0.129156 | 0.3029 | 230.14% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.013162 | 0.043406 | 0.3032 | 229.78% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010317 | 0.033177 | 0.3110 | 221.58% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.181635 | 0.579452 | 0.3135 | 219.02% |
