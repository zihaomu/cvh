# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/1a48656_to_4d92e77_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/1a48656_to_4d92e77_stable_headers/core_mat_s3_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `4d92e776af0ccb9da00aca7f0720a2f928c60e74`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `19 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `19 / 716`
- Geomean speedup: `1.0094`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000075 | 0.000102 | 0.7353 | 36.00% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005078 | 0.006020 | 0.8435 | 18.55% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000053 | 0.000062 | 0.8548 | 16.98% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000053 | 0.000062 | 0.8548 | 16.98% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.007488 | 0.008593 | 0.8714 | 14.76% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.007491 | 0.008586 | 0.8725 | 14.62% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000050 | 0.000057 | 0.8772 | 14.00% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000051 | 0.000058 | 0.8793 | 13.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000438 | 0.000497 | 0.8813 | 13.47% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000447 | 0.000507 | 0.8817 | 13.42% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000583 | 0.000653 | 0.8928 | 12.01% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.048296 | 0.053484 | 0.9030 | 10.74% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000150 | 0.000164 | 0.9146 | 9.33% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.084162 | 0.091958 | 0.9152 | 9.26% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.087032 | 0.095082 | 0.9153 | 9.25% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.084523 | 0.092301 | 0.9157 | 9.20% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.088340 | 0.095708 | 0.9230 | 8.34% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000012 | 0.000013 | 0.9231 | 8.33% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.077368 | 0.083565 | 0.9258 | 8.01% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.077273 | 0.083297 | 0.9277 | 7.80% |
