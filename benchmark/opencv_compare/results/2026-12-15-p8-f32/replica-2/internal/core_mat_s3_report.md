# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_4e86ab1_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_4e86ab1_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `25`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3106`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.071892 | 0.126966 | 0.5662 | 76.61% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.003466 | 0.004904 | 0.7068 | 41.49% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.067493 | 0.094686 | 0.7128 | 40.29% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000519 | 0.000712 | 0.7289 | 37.19% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.075893 | 0.100607 | 0.7544 | 32.56% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.081561 | 0.098393 | 0.8289 | 20.64% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007860 | 0.009383 | 0.8377 | 19.38% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.106505 | 0.126280 | 0.8434 | 18.57% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.075866 | 0.089108 | 0.8514 | 17.45% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000055 | 0.000064 | 0.8594 | 16.36% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000055 | 0.000063 | 0.8730 | 14.55% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.104951 | 0.119708 | 0.8767 | 14.06% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000055 | 0.000062 | 0.8871 | 12.73% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 3.440032 | 3.861319 | 0.8909 | 12.25% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000055 | 0.000061 | 0.9016 | 10.91% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007415 | 0.008220 | 0.9021 | 10.86% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000056 | 0.000062 | 0.9032 | 10.71% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000056 | 0.000062 | 0.9032 | 10.71% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000054 | 0.000059 | 0.9153 | 9.26% |
