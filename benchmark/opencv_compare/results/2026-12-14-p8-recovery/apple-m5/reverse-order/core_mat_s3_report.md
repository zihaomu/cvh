# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s3_baseline.csv`
- Current CSV: `core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `35`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0998`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000077 | 0.000131 | 0.5878 | 70.13% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000079 | 0.000131 | 0.6031 | 65.82% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000065 | 0.000102 | 0.6373 | 56.92% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000065 | 0.000102 | 0.6373 | 56.92% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000029 | 0.6552 | 52.63% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000029 | 0.000044 | 0.6591 | 51.72% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000029 | 0.000042 | 0.6905 | 44.83% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000156 | 0.000204 | 0.7647 | 30.77% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000096 | 0.000119 | 0.8067 | 23.96% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000081 | 0.000100 | 0.8100 | 23.46% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000083 | 0.000102 | 0.8137 | 22.89% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.056673 | 0.067198 | 0.8434 | 18.57% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000100 | 0.000117 | 0.8547 | 17.00% |
| suite=core_mat, op=TRANSFORM, variant=F32_C3_TO_C4, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.008290 | 0.009560 | 0.8672 | 15.32% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.392667 | 0.448356 | 0.8758 | 14.18% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000065 | 0.000073 | 0.8904 | 12.31% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.192721 | 1.337112 | 0.8920 | 12.11% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.191088 | 1.324158 | 0.8995 | 11.17% |
