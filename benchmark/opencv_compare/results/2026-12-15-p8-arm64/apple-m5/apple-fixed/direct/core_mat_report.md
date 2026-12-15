# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_baseline.csv`
- Current CSV: `core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `414`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9161`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.357417 | 0.916644 | 0.3899 | 156.46% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.028344 | 0.067719 | 0.4186 | 138.92% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.297033 | 0.648262 | 0.4582 | 118.25% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.005696 | 0.012398 | 0.4594 | 117.66% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.028644 | 0.058023 | 0.4937 | 102.57% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.017063 | 0.034306 | 0.4974 | 101.05% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.006387 | 0.012267 | 0.5207 | 92.06% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.010788 | 0.019333 | 0.5580 | 79.21% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000083 | 0.000140 | 0.5929 | 68.67% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010738 | 0.018073 | 0.5941 | 68.31% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009012 | 0.015029 | 0.5996 | 66.77% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009044 | 0.014863 | 0.6085 | 64.34% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.029765 | 0.048692 | 0.6113 | 63.59% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000019 | 0.000031 | 0.6129 | 63.16% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000008 | 0.000013 | 0.6154 | 62.50% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000008 | 0.000013 | 0.6154 | 62.50% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.004419 | 0.007108 | 0.6217 | 60.85% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.266327 | 0.421654 | 0.6316 | 58.32% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.030904 | 0.048540 | 0.6367 | 57.07% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.036656 | 0.056817 | 0.6452 | 55.00% |
