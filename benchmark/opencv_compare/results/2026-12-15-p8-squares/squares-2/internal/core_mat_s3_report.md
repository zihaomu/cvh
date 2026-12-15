# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `17`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0379`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.009194 | 0.012511 | 0.7349 | 36.08% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.003028 | 0.003606 | 0.8397 | 19.09% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.056835 | 0.065649 | 0.8657 | 15.51% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.027000 | 0.030591 | 0.8826 | 13.30% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.019637 | 0.022186 | 0.8851 | 12.98% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.019613 | 0.022137 | 0.8860 | 12.87% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.010243 | 0.011472 | 0.8929 | 12.00% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012365 | 0.013777 | 0.8975 | 11.42% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.024419 | 0.027155 | 0.8992 | 11.20% |
| suite=core_mat, op=EXTRACT_CHANNEL, variant=last_channel, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.026974 | 0.029916 | 0.9017 | 10.91% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012900 | 0.014150 | 0.9117 | 9.69% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.050799 | 0.055560 | 0.9143 | 9.37% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012670 | 0.013795 | 0.9184 | 8.88% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.014914 | 0.016199 | 0.9207 | 8.62% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.090753 | 0.098323 | 0.9230 | 8.34% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.009837 | 0.010646 | 0.9240 | 8.22% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000062 | 0.000067 | 0.9254 | 8.06% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.017461 | 0.018811 | 0.9282 | 7.73% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000169 | 0.000182 | 0.9286 | 7.69% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.344421 | 0.370559 | 0.9295 | 7.59% |
