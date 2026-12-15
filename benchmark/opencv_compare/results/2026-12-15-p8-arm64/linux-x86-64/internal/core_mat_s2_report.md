# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_742cfe4_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_742cfe4_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `47`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3703`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000118 | 0.000180 | 0.6556 | 52.54% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000121 | 0.000180 | 0.6722 | 48.76% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000119 | 0.000165 | 0.7212 | 38.66% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000098 | 0.000133 | 0.7368 | 35.71% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000610 | 0.000804 | 0.7587 | 31.80% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000060 | 0.000079 | 0.7595 | 31.67% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.003400 | 0.004476 | 0.7596 | 31.65% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.004021 | 0.005293 | 0.7597 | 31.63% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000316 | 0.000409 | 0.7726 | 29.43% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000105 | 0.000135 | 0.7778 | 28.57% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000063 | 0.000080 | 0.7875 | 26.98% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000063 | 0.000080 | 0.7875 | 26.98% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000053 | 0.000067 | 0.7910 | 26.42% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000107 | 0.000135 | 0.7926 | 26.17% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000065 | 0.000082 | 0.7927 | 26.15% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000051 | 0.000064 | 0.7969 | 25.49% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.001932 | 0.002420 | 0.7983 | 25.26% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000016 | 0.000020 | 0.8000 | 25.00% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000206 | 0.000257 | 0.8016 | 24.76% |
| suite=core_mat, op=CONVERT_SCALE_ABS, variant=alpha_1_25_beta_3, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000880 | 0.001095 | 0.8037 | 24.43% |
