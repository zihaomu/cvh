# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/8bcf50b_to_f1d1760_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/8bcf50b_to_f1d1760_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `16`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0186`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000776 | 0.001093 | 0.7100 | 40.85% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.074634 | 0.096746 | 0.7714 | 29.63% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.013017 | 0.016002 | 0.8135 | 22.93% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.092087 | 0.107467 | 0.8569 | 16.70% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000031 | 0.000035 | 0.8857 | 12.90% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000699 | 0.000783 | 0.8927 | 12.02% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000043 | 0.000048 | 0.8958 | 11.63% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.085379 | 0.094733 | 0.9013 | 10.96% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000196 | 0.000214 | 0.9159 | 9.18% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.000044 | 0.000048 | 0.9167 | 9.09% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.343197 | 0.373704 | 0.9184 | 8.89% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000068 | 0.000074 | 0.9189 | 8.82% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 6.647379 | 7.197540 | 0.9236 | 8.28% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000198 | 0.000214 | 0.9252 | 8.08% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000198 | 0.000214 | 0.9252 | 8.08% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000198 | 0.000214 | 0.9252 | 8.08% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.983170 | 1.061668 | 0.9261 | 7.98% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.338965 | 0.365144 | 0.9283 | 7.72% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.003173 | 0.003411 | 0.9302 | 7.50% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000120 | 0.000129 | 0.9302 | 7.50% |
