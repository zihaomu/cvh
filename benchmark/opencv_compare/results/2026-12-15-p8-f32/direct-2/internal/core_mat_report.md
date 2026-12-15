# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/8bcf50b_to_f1d1760_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/8bcf50b_to_f1d1760_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `28`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0102`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.009826 | 0.014594 | 0.6733 | 48.52% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=640x480C3, allocation_mode=reuse | 0.033521 | 0.043936 | 0.7630 | 31.07% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008721 | 0.011043 | 0.7897 | 26.63% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.015357 | 0.018671 | 0.8225 | 21.58% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.025951 | 0.030209 | 0.8590 | 16.41% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.018621 | 0.021199 | 0.8784 | 13.84% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.004895 | 0.005563 | 0.8799 | 13.65% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000548 | 0.000621 | 0.8824 | 13.32% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.084912 | 0.096152 | 0.8831 | 13.24% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.050271 | 0.056837 | 0.8845 | 13.06% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.698501 | 0.786901 | 0.8877 | 12.66% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000064 | 0.000072 | 0.8889 | 12.50% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000017 | 0.000019 | 0.8947 | 11.76% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.697906 | 0.779354 | 0.8955 | 11.67% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.699782 | 0.780393 | 0.8967 | 11.52% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.700002 | 0.779901 | 0.8976 | 11.41% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.107966 | 0.120159 | 0.8985 | 11.29% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.108123 | 0.120055 | 0.9006 | 11.04% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.107885 | 0.119744 | 0.9010 | 10.99% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000310 | 0.000344 | 0.9012 | 10.97% |
