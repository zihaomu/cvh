# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_ddbd529_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_ddbd529_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `41`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3356`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000054 | 0.000112 | 0.4821 | 107.41% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000044 | 0.000082 | 0.5366 | 86.36% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000056 | 0.000076 | 0.7368 | 35.71% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000066 | 0.000089 | 0.7416 | 34.85% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.010405 | 0.013501 | 0.7707 | 29.75% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000062 | 0.000080 | 0.7750 | 29.03% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000073 | 0.000092 | 0.7935 | 26.03% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.045419 | 0.056255 | 0.8074 | 23.86% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000124 | 0.000149 | 0.8322 | 20.16% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.052856 | 0.062281 | 0.8487 | 17.83% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006220 | 0.007248 | 0.8582 | 16.53% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.016546 | 0.019275 | 0.8584 | 16.49% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000064 | 0.000074 | 0.8649 | 15.62% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018975 | 0.021935 | 0.8651 | 15.60% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012132 | 0.014010 | 0.8660 | 15.48% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000065 | 0.000075 | 0.8667 | 15.38% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.013510 | 0.015356 | 0.8798 | 13.66% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000066 | 0.000075 | 0.8800 | 13.64% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.556023 | 0.631799 | 0.8801 | 13.63% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.055326 | 0.062724 | 0.8821 | 13.37% |
