# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-filter-fix-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-p8-filter-fix-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s3_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `131 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `130 / 716`
- Geomean speedup: `0.9858`

## Boundary Differences

| Case | Baseline ms | Current ms | Legacy failed | Exact failed |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000500 | 0.000540 | True | False |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.081704 | 0.135504 | 0.6030 | 65.85% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.502877 | 0.620854 | 0.8100 | 23.46% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.038392 | 0.047354 | 0.8107 | 23.34% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007433 | 0.009165 | 0.8110 | 23.30% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.082360 | 0.101508 | 0.8114 | 23.25% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.065758 | 0.080906 | 0.8128 | 23.04% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000971 | 0.001194 | 0.8132 | 22.97% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.018094 | 0.022173 | 0.8160 | 22.54% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.356548 | 0.435287 | 0.8191 | 22.08% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.116740 | 0.141925 | 0.8225 | 21.57% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.356517 | 0.433140 | 0.8231 | 21.49% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.462406 | 0.561394 | 0.8237 | 21.41% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.045583 | 0.054925 | 0.8299 | 20.49% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.045663 | 0.054910 | 0.8316 | 20.25% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.487212 | 0.585319 | 0.8324 | 20.14% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.490965 | 0.589294 | 0.8331 | 20.03% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000125 | 0.000150 | 0.8333 | 20.00% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.081633 | 0.097506 | 0.8372 | 19.44% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.054827 | 0.065419 | 0.8381 | 19.32% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.334181 | 0.398200 | 0.8392 | 19.16% |
