# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_s5_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `8 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `8 / 716`
- Geomean speedup: `1.0024`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.003637 | 0.006468 | 0.5623 | 77.84% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000079 | 0.000111 | 0.7117 | 40.51% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000330 | 0.000403 | 0.8189 | 22.12% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005229 | 0.006315 | 0.8280 | 20.77% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.088293 | 0.100461 | 0.8789 | 13.78% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000566 | 0.000629 | 0.8998 | 11.13% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017474 | 0.019283 | 0.9062 | 10.35% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.065673 | 0.072174 | 0.9099 | 9.90% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000576 | 0.000620 | 0.9290 | 7.64% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000718 | 0.000763 | 0.9410 | 6.27% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000218 | 0.000231 | 0.9437 | 5.96% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 3.727131 | 3.946226 | 0.9445 | 5.88% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010838 | 0.011468 | 0.9451 | 5.81% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000052 | 0.000055 | 0.9455 | 5.77% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.016955 | 0.017872 | 0.9487 | 5.41% |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 14.797339 | 15.585066 | 0.9495 | 5.32% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.059334 | 0.062472 | 0.9498 | 5.29% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 14.874514 | 15.653357 | 0.9502 | 5.24% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.034528 | 0.036329 | 0.9504 | 5.22% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000195 | 0.000205 | 0.9512 | 5.13% |
