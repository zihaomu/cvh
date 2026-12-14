# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-residual-evidence/internal/5aded64_to_bb1364a_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-p8-residual-evidence/internal/5aded64_to_bb1364a_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `52`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3317`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000044 | 0.000100 | 0.4400 | 127.27% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000156 | 0.000327 | 0.4771 | 109.62% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000123 | 0.000244 | 0.5041 | 98.37% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000044 | 0.000085 | 0.5176 | 93.18% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000335 | 0.000644 | 0.5202 | 92.24% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000338 | 0.000646 | 0.5232 | 91.12% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000265 | 0.000502 | 0.5279 | 89.43% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000252 | 0.000471 | 0.5350 | 86.90% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000046 | 0.000083 | 0.5542 | 80.43% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.002106 | 0.003550 | 0.5932 | 68.57% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000152 | 0.000235 | 0.6468 | 54.61% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000302 | 0.000460 | 0.6565 | 52.32% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000277 | 0.000417 | 0.6643 | 50.54% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000302 | 0.000452 | 0.6681 | 49.67% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000342 | 0.000510 | 0.6706 | 49.12% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000087 | 0.000129 | 0.6744 | 48.28% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000360 | 0.000529 | 0.6805 | 46.94% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.003681 | 0.005304 | 0.6940 | 44.09% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000371 | 0.000510 | 0.7275 | 37.47% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009763 | 0.013271 | 0.7357 | 35.93% |
