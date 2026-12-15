# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_898c8e0_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_898c8e0_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `26`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3903`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000062 | 0.000183 | 0.3388 | 195.16% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.018598 | 0.028566 | 0.6511 | 53.60% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000120 | 0.000182 | 0.6593 | 51.67% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000120 | 0.000177 | 0.6780 | 47.50% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000121 | 0.000178 | 0.6798 | 47.11% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000204 | 0.000259 | 0.7876 | 26.96% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.021504 | 0.026725 | 0.8046 | 24.28% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.015701 | 0.018906 | 0.8305 | 20.41% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000052 | 0.000062 | 0.8387 | 19.23% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000060 | 0.000071 | 0.8451 | 18.33% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.104380 | 1.265647 | 0.8726 | 14.60% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000581 | 0.000648 | 0.8966 | 11.53% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000061 | 0.000068 | 0.8971 | 11.48% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.016555 | 0.018374 | 0.9010 | 10.99% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000196 | 0.000217 | 0.9032 | 10.71% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.016564 | 0.018300 | 0.9051 | 10.48% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.028248 | 0.031195 | 0.9055 | 10.43% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000099 | 0.000109 | 0.9083 | 10.10% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.011497 | 1.112103 | 0.9095 | 9.95% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.024895 | 0.027276 | 0.9127 | 9.56% |
