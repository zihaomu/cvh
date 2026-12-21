# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/core_mat_s3_current.csv`
- Revisions: `dd9233a476e5d4eb3b17660e31b12efd84058ebf` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `14 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `14 / 716`
- Geomean speedup: `0.9969`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.719044 | 1.196314 | 0.6010 | 66.38% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.719294 | 1.195459 | 0.6017 | 66.20% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.106385 | 0.176031 | 0.6044 | 65.47% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.106309 | 0.175780 | 0.6048 | 65.35% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.087635 | 0.123901 | 0.7073 | 41.38% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.036033 | 0.048624 | 0.7411 | 34.94% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.021065 | 0.026417 | 0.7974 | 25.41% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.020910 | 0.025867 | 0.8084 | 23.71% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.034454 | 0.041915 | 0.8220 | 21.65% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.041972 | 0.050386 | 0.8330 | 20.05% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.537478 | 0.606126 | 0.8867 | 12.77% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000347 | 0.000389 | 0.8920 | 12.10% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042827 | 0.047193 | 0.9075 | 10.19% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.043196 | 0.047202 | 0.9151 | 9.27% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000095 | 0.000102 | 0.9314 | 7.37% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.240125 | 0.257534 | 0.9324 | 7.25% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.049807 | 0.053361 | 0.9334 | 7.14% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000016 | 0.9375 | 6.67% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000016 | 0.9375 | 6.67% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.500580 | 0.533882 | 0.9376 | 6.65% |
