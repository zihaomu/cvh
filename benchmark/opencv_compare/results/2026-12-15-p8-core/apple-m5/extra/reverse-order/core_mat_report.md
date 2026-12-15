# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_baseline.csv`
- Current CSV: `core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `14`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3404`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000044 | 0.000060 | 0.7333 | 36.36% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.185963 | 0.218317 | 0.8518 | 17.40% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.346656 | 1.561275 | 0.8625 | 15.94% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.026885 | 0.031046 | 0.8660 | 15.48% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.006590 | 0.007562 | 0.8715 | 14.75% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000069 | 0.000079 | 0.8734 | 14.49% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001012 | 0.001144 | 0.8846 | 13.04% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000110 | 0.000123 | 0.8943 | 11.82% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000081 | 0.000090 | 0.9000 | 11.11% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.154713 | 0.170508 | 0.9074 | 10.21% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000167 | 0.000183 | 0.9126 | 9.58% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000042 | 0.000046 | 0.9130 | 9.52% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000058 | 0.000063 | 0.9206 | 8.62% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000131 | 0.000142 | 0.9225 | 8.40% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.382121 | 0.411433 | 0.9288 | 7.67% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.383181 | 0.412202 | 0.9296 | 7.57% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000081 | 0.000087 | 0.9310 | 7.41% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000092 | 0.000098 | 0.9388 | 6.52% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 5.880106 | 6.259758 | 0.9394 | 6.46% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.157971 | 0.167269 | 0.9444 | 5.89% |
