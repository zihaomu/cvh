# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_baseline.csv`
- Current CSV: `core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `112`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3732`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.466263 | 0.827621 | 0.5634 | 77.50% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018944 | 0.029950 | 0.6325 | 58.10% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.049298 | 0.074179 | 0.6646 | 50.47% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.318094 | 0.476979 | 0.6669 | 49.95% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018983 | 0.027175 | 0.6985 | 43.15% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.139804 | 0.199377 | 0.7012 | 42.61% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.087971 | 0.124796 | 0.7049 | 41.86% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.061285 | 0.085683 | 0.7153 | 39.81% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.043648 | 0.060465 | 0.7219 | 38.53% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.068525 | 0.094808 | 0.7228 | 38.36% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.055985 | 0.077302 | 0.7242 | 38.08% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.044194 | 0.060960 | 0.7250 | 37.94% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000133 | 0.000183 | 0.7268 | 37.59% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.035023 | 0.047835 | 0.7322 | 36.58% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.049544 | 0.067648 | 0.7324 | 36.54% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.303779 | 0.413242 | 0.7351 | 36.03% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.240471 | 0.324885 | 0.7402 | 35.10% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.078452 | 0.105967 | 0.7403 | 35.07% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.049958 | 0.067317 | 0.7421 | 34.75% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.112625 | 0.147131 | 0.7655 | 30.64% |
