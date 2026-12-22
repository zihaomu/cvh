# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_s4_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `33 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `33 / 716`
- Geomean speedup: `0.9954`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000151 | 0.000298 | 0.5067 | 97.35% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000354 | 0.000654 | 0.5413 | 84.75% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000107 | 0.000192 | 0.5573 | 79.44% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000107 | 0.000190 | 0.5632 | 77.57% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000113 | 0.000195 | 0.5795 | 72.57% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000042 | 0.000070 | 0.6000 | 66.67% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000053 | 0.000088 | 0.6023 | 66.04% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000070 | 0.000114 | 0.6140 | 62.86% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000070 | 0.000112 | 0.6250 | 60.00% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000120 | 0.000189 | 0.6349 | 57.50% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000229 | 0.000360 | 0.6361 | 57.21% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000029 | 0.6552 | 52.63% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000202 | 0.000296 | 0.6824 | 46.53% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000090 | 0.000130 | 0.6923 | 44.44% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.003928 | 0.005390 | 0.7288 | 37.22% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000125 | 0.000158 | 0.7911 | 26.40% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000111 | 0.000139 | 0.7986 | 25.23% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000226 | 0.000283 | 0.7986 | 25.22% |
| suite=core_mat, op=CONVERT_SCALE_ABS, variant=alpha_1_25_beta_3, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000565 | 0.000707 | 0.7992 | 25.13% |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000230 | 0.000286 | 0.8042 | 24.35% |
