# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/401ce9c_to_898c8e0_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/401ce9c_to_898c8e0_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `49`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0852`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.007891 | 0.010776 | 0.7323 | 36.56% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.008003 | 0.010771 | 0.7430 | 34.59% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006724 | 0.008883 | 0.7570 | 32.11% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018891 | 0.023376 | 0.8081 | 23.74% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018684 | 0.022623 | 0.8259 | 21.08% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.019098 | 0.023087 | 0.8272 | 20.89% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.077364 | 0.092049 | 0.8405 | 18.98% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.078032 | 0.092391 | 0.8446 | 18.40% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.235996 | 0.276644 | 0.8531 | 17.22% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.047148 | 0.055240 | 0.8535 | 17.16% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.034785 | 0.040710 | 0.8545 | 17.03% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.237824 | 0.278064 | 0.8553 | 16.92% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006078 | 0.007053 | 0.8618 | 16.04% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.121649 | 0.141050 | 0.8625 | 15.95% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001124 | 0.001293 | 0.8693 | 15.04% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.047751 | 0.054380 | 0.8781 | 13.88% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000080 | 0.000091 | 0.8791 | 13.75% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.042423 | 0.047781 | 0.8879 | 12.63% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.081508 | 0.091758 | 0.8883 | 12.58% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018211 | 0.020338 | 0.8954 | 11.68% |
