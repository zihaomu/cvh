# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/401ce9c_to_9c643e1_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/401ce9c_to_9c643e1_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `24`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0000`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000761 | 0.001242 | 0.6127 | 63.21% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.287546 | 0.424091 | 0.6780 | 47.49% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 4.512256 | 6.229581 | 0.7243 | 38.06% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.037181 | 0.051313 | 0.7246 | 38.01% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.208010 | 0.276538 | 0.7522 | 32.94% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.046981 | 0.061298 | 0.7664 | 30.47% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.456247 | 0.575300 | 0.7931 | 26.09% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000250 | 0.000315 | 0.7937 | 26.00% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 5.352749 | 6.698520 | 0.7991 | 25.14% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.307579 | 0.366875 | 0.8384 | 19.28% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000211 | 0.000249 | 0.8474 | 18.01% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.092211 | 0.108669 | 0.8485 | 17.85% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.003205 | 1.179912 | 0.8502 | 17.61% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.066896 | 0.078514 | 0.8520 | 17.37% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.014094 | 0.016254 | 0.8671 | 15.33% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010466 | 0.011676 | 0.8964 | 11.56% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.823290 | 0.915758 | 0.8990 | 11.23% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.453074 | 0.502511 | 0.9016 | 10.91% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.331904 | 0.366109 | 0.9066 | 10.31% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.007894 | 0.008692 | 0.9082 | 10.11% |
