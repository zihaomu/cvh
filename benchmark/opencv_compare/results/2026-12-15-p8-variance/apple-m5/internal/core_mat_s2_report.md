# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s2_baseline.csv`
- Current CSV: `core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `82`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2579`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000025 | 0.7600 | 31.58% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000019 | 0.000025 | 0.7600 | 31.58% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000035 | 0.000044 | 0.7955 | 25.71% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000096 | 0.000119 | 0.8067 | 23.96% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.028465 | 0.034981 | 0.8137 | 22.89% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.115263 | 0.141519 | 0.8145 | 22.78% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.167735 | 0.205298 | 0.8170 | 22.39% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000104 | 0.000127 | 0.8189 | 22.12% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000019 | 0.000023 | 0.8261 | 21.05% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.027960 | 0.033687 | 0.8300 | 20.48% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000144 | 0.000173 | 0.8324 | 20.14% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000148 | 0.000177 | 0.8362 | 19.59% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000098 | 0.000115 | 0.8522 | 17.35% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000277 | 0.000325 | 0.8523 | 17.33% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000096 | 0.000112 | 0.8571 | 16.67% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000096 | 0.000112 | 0.8571 | 16.67% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000127 | 0.000148 | 0.8581 | 16.54% |
