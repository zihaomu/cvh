# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-simd-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-p8-simd-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_s6_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `57 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `57 / 716`
- Geomean speedup: `1.0176`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | neon |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | opencv_ui | neon |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | neon |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | opencv_ui | neon |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.042058 | 0.064219 | 0.6549 | 52.69% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.239810 | 0.330040 | 0.7266 | 37.63% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042606 | 0.058329 | 0.7304 | 36.90% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.134044 | 0.180838 | 0.7412 | 34.91% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.263685 | 0.344200 | 0.7661 | 30.53% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000023 | 0.8261 | 21.05% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.482125 | 0.570910 | 0.8445 | 18.42% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000044 | 0.000052 | 0.8462 | 18.18% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.489808 | 0.575785 | 0.8507 | 17.55% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.043835 | 0.051404 | 0.8528 | 17.27% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.044010 | 0.051475 | 0.8550 | 16.96% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.060021 | 0.070140 | 0.8557 | 16.86% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.010704 | 0.012471 | 0.8583 | 16.51% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.010825 | 0.012544 | 0.8630 | 15.88% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.279819 | 0.324202 | 0.8631 | 15.86% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009815 | 0.011365 | 0.8636 | 15.79% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.017410 | 0.020152 | 0.8639 | 15.75% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.017737 | 0.020504 | 0.8651 | 15.60% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.026606 | 0.030710 | 0.8664 | 15.43% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.035454 | 0.040869 | 0.8675 | 15.27% |
