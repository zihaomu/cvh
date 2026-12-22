# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_s5_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `12 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `12 / 716`
- Geomean speedup: `1.0050`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000196 | 0.000380 | 0.5158 | 93.88% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.006941 | 0.010242 | 0.6777 | 47.56% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.024780 | 0.036345 | 0.6818 | 46.67% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010566 | 0.014528 | 0.7273 | 37.50% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007189 | 0.009881 | 0.7276 | 37.45% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.026238 | 0.034989 | 0.7499 | 33.35% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.015442 | 0.020286 | 0.7612 | 31.37% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012049 | 0.015026 | 0.8019 | 24.71% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.093245 | 0.115257 | 0.8090 | 23.61% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040507 | 0.049293 | 0.8218 | 21.69% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040526 | 0.049284 | 0.8223 | 21.61% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.625685 | 0.760484 | 0.8227 | 21.54% |
| suite=core_mat, op=EXP, variant=f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.154010 | 0.166295 | 0.9261 | 7.98% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000014 | 0.000015 | 0.9333 | 7.14% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000360 | 0.000385 | 0.9351 | 6.94% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000611 | 0.000651 | 0.9386 | 6.55% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.006523 | 0.006893 | 0.9463 | 5.67% |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precomputed_workspace | 0.600725 | 0.630617 | 0.9526 | 4.98% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000021 | 0.000022 | 0.9545 | 4.76% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.564306 | 0.580962 | 0.9713 | 2.95% |
