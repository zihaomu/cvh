# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-simd-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-p8-simd-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_s5_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `68 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `67 / 716`
- Geomean speedup: `0.9966`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | neon |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | opencv_ui | neon |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | neon |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | opencv_ui | neon |

## Boundary Differences

| Case | Baseline ms | Current ms | Legacy failed | Exact failed |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000075 | 0.000081 | True | False |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.072517 | 0.169046 | 0.4290 | 133.11% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.080269 | 0.175535 | 0.4573 | 118.68% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.048213 | 0.092077 | 0.5236 | 90.98% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.081627 | 0.148304 | 0.5504 | 81.68% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.072367 | 0.130854 | 0.5530 | 80.82% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.081625 | 0.138965 | 0.5874 | 70.25% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.070237 | 0.113288 | 0.6200 | 61.29% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.059838 | 0.089287 | 0.6702 | 49.21% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000065 | 0.000094 | 0.6915 | 44.62% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.074983 | 0.106606 | 0.7034 | 42.17% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.050054 | 0.069450 | 0.7207 | 38.75% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.021754 | 0.029731 | 0.7317 | 36.67% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016704 | 0.022287 | 0.7495 | 33.42% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.105813 | 0.134827 | 0.7848 | 27.42% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.188081 | 0.234333 | 0.8026 | 24.59% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.026802 | 0.033302 | 0.8048 | 24.25% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.010496 | 0.012723 | 0.8250 | 21.22% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.036958 | 0.044181 | 0.8365 | 19.54% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000192 | 0.000229 | 0.8384 | 19.27% |
