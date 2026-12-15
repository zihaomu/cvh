# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s2_baseline.csv`
- Current CSV: `core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `58`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.4249`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.034517 | 0.072421 | 0.4766 | 109.81% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008821 | 0.012948 | 0.6813 | 46.79% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.065825 | 0.096206 | 0.6842 | 46.15% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000112 | 0.000158 | 0.7089 | 41.07% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.045910 | 0.064504 | 0.7117 | 40.50% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.011717 | 0.016337 | 0.7172 | 39.43% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.029792 | 0.039379 | 0.7565 | 32.18% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.088175 | 0.114592 | 0.7695 | 29.96% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.386300 | 0.495298 | 0.7799 | 28.22% |
| suite=core_mat, op=CONVERT_SCALE_ABS, variant=alpha_1_25_beta_3, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 2.015085 | 2.582748 | 0.7802 | 28.17% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017202 | 0.021769 | 0.7902 | 26.55% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017196 | 0.021742 | 0.7909 | 26.44% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.118392 | 0.149065 | 0.7942 | 25.91% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011954 | 0.014942 | 0.8000 | 25.00% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.202767 | 0.247171 | 0.8204 | 21.90% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.203056 | 0.244769 | 0.8296 | 20.54% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.012350 | 0.014810 | 0.8339 | 19.92% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.290815 | 0.344460 | 0.8443 | 18.45% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.031690 | 0.037519 | 0.8446 | 18.39% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.032042 | 0.037344 | 0.8580 | 16.55% |
