# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_a3b06a7_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_a3b06a7_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `49`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3095`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.010937 | 0.014919 | 0.7331 | 36.41% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.040990 | 0.052609 | 0.7791 | 28.35% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.039683 | 0.050830 | 0.7807 | 28.09% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.033750 | 0.041486 | 0.8135 | 22.92% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000061 | 0.000074 | 0.8243 | 21.31% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.028025 | 0.033908 | 0.8265 | 20.99% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.085889 | 0.102283 | 0.8397 | 19.09% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009747 | 0.011491 | 0.8482 | 17.89% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000064 | 0.000075 | 0.8533 | 17.19% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008536 | 0.009960 | 0.8570 | 16.68% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000062 | 0.000072 | 0.8611 | 16.13% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=640x480C3, allocation_mode=reuse | 0.029122 | 0.033674 | 0.8648 | 15.63% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000058 | 0.000067 | 0.8657 | 15.52% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.044216 | 0.050883 | 0.8690 | 15.08% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038466 | 0.044074 | 0.8728 | 14.58% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038402 | 0.043867 | 0.8754 | 14.23% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.117190 | 0.133249 | 0.8795 | 13.70% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010290 | 0.011612 | 0.8862 | 12.85% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000064 | 0.000072 | 0.8889 | 12.50% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.027991 | 0.031426 | 0.8907 | 12.27% |
