# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/401ce9c_to_57a4df8_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/401ce9c_to_57a4df8_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `23`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0472`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000075 | 0.000140 | 0.5357 | 86.67% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000073 | 0.000125 | 0.5840 | 71.23% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000098 | 0.000167 | 0.5868 | 70.41% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000090 | 0.000152 | 0.5921 | 68.89% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000090 | 0.000150 | 0.6000 | 66.67% |
| suite=core_mat, op=RANDU, variant=C1, depth=CV_8U, channels=1, layout=roi, shape=320x240, allocation_mode=reuse | 0.166296 | 0.236932 | 0.7019 | 42.48% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.124749 | 0.172415 | 0.7235 | 38.21% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.124872 | 0.171934 | 0.7263 | 37.69% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.811584 | 1.104789 | 0.7346 | 36.13% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.811578 | 1.104313 | 0.7349 | 36.07% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.045856 | 0.061168 | 0.7497 | 33.39% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000126 | 0.000160 | 0.7875 | 26.98% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.096564 | 0.113792 | 0.8486 | 17.84% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 7.172600 | 8.268472 | 0.8675 | 15.28% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.368402 | 0.419713 | 0.8777 | 13.93% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 7.948745 | 9.055832 | 0.8777 | 13.93% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000132 | 0.000150 | 0.8800 | 13.64% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011036 | 0.012336 | 0.8946 | 11.78% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.487898 | 0.543548 | 0.8976 | 11.41% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005634 | 0.006227 | 0.9048 | 10.53% |
