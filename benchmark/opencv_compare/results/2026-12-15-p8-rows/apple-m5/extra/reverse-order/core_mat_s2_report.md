# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s2_baseline.csv`
- Current CSV: `core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `36`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.7413`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.065994 | 0.081775 | 0.8070 | 23.91% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000167 | 0.000204 | 0.8186 | 22.16% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.277300 | 0.328302 | 0.8446 | 18.39% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.226979 | 0.264494 | 0.8582 | 16.53% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009506 | 0.010965 | 0.8669 | 15.35% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.036052 | 0.041540 | 0.8679 | 15.22% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.227585 | 0.261692 | 0.8697 | 14.99% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.277540 | 0.318975 | 0.8701 | 14.93% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.228017 | 0.260925 | 0.8739 | 14.43% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.042063 | 0.047994 | 0.8764 | 14.10% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000173 | 0.000196 | 0.8827 | 13.29% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.280931 | 0.318248 | 0.8827 | 13.28% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.057240 | 0.064798 | 0.8834 | 13.20% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.400250 | 0.452588 | 0.8844 | 13.08% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.057537 | 0.064975 | 0.8855 | 12.93% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.053135 | 0.059954 | 0.8863 | 12.83% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.042244 | 0.047544 | 0.8885 | 12.55% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.121415 | 0.136294 | 0.8908 | 12.25% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.041188 | 0.046077 | 0.8939 | 11.87% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.024512 | 0.027373 | 0.8955 | 11.67% |
