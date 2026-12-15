# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/401ce9c_to_9c643e1_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/401ce9c_to_9c643e1_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `17`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9988`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000043 | 0.000078 | 0.5513 | 81.40% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000784 | 0.001073 | 0.7307 | 36.86% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.499697 | 0.665527 | 0.7508 | 33.19% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.089088 | 0.115296 | 0.7727 | 29.42% |
| suite=core_mat, op=RANDU, variant=C1, depth=CV_8U, channels=1, layout=roi, shape=320x240, allocation_mode=reuse | 0.166240 | 0.206266 | 0.8059 | 24.08% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.013034 | 0.016077 | 0.8107 | 23.35% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000116 | 0.000143 | 0.8112 | 23.28% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.092284 | 0.107598 | 0.8577 | 16.59% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008349 | 0.009690 | 0.8616 | 16.06% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009199 | 0.010636 | 0.8649 | 15.62% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008262 | 0.009512 | 0.8686 | 15.13% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000939 | 0.001040 | 0.9029 | 10.76% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010877 | 0.011965 | 0.9091 | 10.00% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005310 | 0.005830 | 0.9108 | 9.79% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005298 | 0.005805 | 0.9127 | 9.57% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010657 | 0.011604 | 0.9184 | 8.89% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.272628 | 1.377260 | 0.9240 | 8.22% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.014455 | 0.015495 | 0.9329 | 7.19% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000015 | 0.000016 | 0.9375 | 6.67% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.014832 | 0.015704 | 0.9445 | 5.88% |
