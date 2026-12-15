# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/401ce9c_to_57a4df8_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/401ce9c_to_57a4df8_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `10`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0531`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.124491 | 0.172928 | 0.7199 | 38.91% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.124831 | 0.172773 | 0.7225 | 38.41% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.809256 | 1.102107 | 0.7343 | 36.19% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.811175 | 1.103844 | 0.7349 | 36.08% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000074 | 0.000087 | 0.8506 | 17.57% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000336 | 0.000386 | 0.8705 | 14.88% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000236 | 0.000260 | 0.9077 | 10.17% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 7.295815 | 7.921168 | 0.9211 | 8.57% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 2.965622 | 3.212812 | 0.9231 | 8.34% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 20.097684 | 21.757791 | 0.9237 | 8.26% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.003412 | 0.003683 | 0.9264 | 7.94% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 7.204750 | 7.764446 | 0.9279 | 7.77% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 1.063694 | 1.145854 | 0.9283 | 7.72% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000063 | 0.000067 | 0.9403 | 6.35% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000193 | 0.000203 | 0.9507 | 5.18% |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000196 | 0.000206 | 0.9515 | 5.10% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000021 | 0.000022 | 0.9545 | 4.76% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000021 | 0.000022 | 0.9545 | 4.76% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000022 | 0.000023 | 0.9565 | 4.55% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000221 | 0.000231 | 0.9567 | 4.52% |
