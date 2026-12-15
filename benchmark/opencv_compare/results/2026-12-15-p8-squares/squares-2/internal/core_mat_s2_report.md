# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `22`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0317`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038457 | 0.076232 | 0.5045 | 98.23% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038209 | 0.075693 | 0.5048 | 98.10% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000069 | 0.000117 | 0.5897 | 69.57% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.022664 | 0.028286 | 0.8012 | 24.81% |
| suite=core_mat, op=EXTRACT_CHANNEL, variant=last_channel, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.024251 | 0.030183 | 0.8035 | 24.46% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.063710 | 0.076915 | 0.8283 | 20.73% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.078124 | 0.092311 | 0.8463 | 18.16% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.008917 | 0.010504 | 0.8489 | 17.80% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001107 | 0.001298 | 0.8529 | 17.25% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.027307 | 0.031935 | 0.8551 | 16.95% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 7.935845 | 9.278829 | 0.8553 | 16.92% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.079438 | 0.091857 | 0.8648 | 15.63% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.047824 | 0.055013 | 0.8693 | 15.03% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.087424 | 0.100107 | 0.8733 | 14.51% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.020080 | 0.022743 | 0.8829 | 13.26% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.019011 | 0.021499 | 0.8843 | 13.09% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010415 | 0.011766 | 0.8852 | 12.97% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.010323 | 0.011521 | 0.8960 | 11.61% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.085698 | 0.094803 | 0.9040 | 10.62% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.148734 | 0.162255 | 0.9167 | 9.09% |
