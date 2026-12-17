# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/core_mat_current.csv`
- Revisions: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1` → `21e49d76cf6e0156f7ac95f43db1ffc613289d9d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `21 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `21 / 716`
- Geomean speedup: `1.0116`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.027362 | 0.034376 | 0.7960 | 25.63% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.027542 | 0.034011 | 0.8098 | 23.49% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.061002 | 0.070251 | 0.8683 | 15.16% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000293 | 0.000337 | 0.8694 | 15.02% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 2.273475 | 2.612690 | 0.8702 | 14.92% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=1920x1080C1, allocation_mode=reuse | 0.120562 | 0.138341 | 0.8715 | 14.75% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.061485 | 0.070447 | 0.8728 | 14.58% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.037833 | 0.043135 | 0.8771 | 14.01% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.038029 | 0.043161 | 0.8811 | 13.49% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.038264 | 0.043418 | 0.8813 | 13.47% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.049815 | 0.055595 | 0.8960 | 11.60% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.038424 | 0.042869 | 0.8963 | 11.57% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000092 | 0.000102 | 0.9020 | 10.87% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000945 | 0.001042 | 0.9069 | 10.26% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.067238 | 0.073472 | 0.9152 | 9.27% |
| suite=core_mat, op=POW, variant=power_1_75_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.496997 | 0.542231 | 0.9166 | 9.10% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.048191 | 0.052459 | 0.9186 | 8.86% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.067622 | 0.073446 | 0.9207 | 8.61% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000070 | 0.000076 | 0.9211 | 8.57% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000073 | 0.000079 | 0.9241 | 8.22% |
