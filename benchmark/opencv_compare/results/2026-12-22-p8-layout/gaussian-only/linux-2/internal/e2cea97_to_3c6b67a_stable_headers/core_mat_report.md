# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/core_mat_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `20 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `20 / 716`
- Geomean speedup: `0.9985`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.026003 | 0.044256 | 0.5876 | 70.20% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.026028 | 0.042200 | 0.6168 | 62.13% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.043445 | 0.061984 | 0.7009 | 42.67% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.033258 | 0.044403 | 0.7490 | 33.51% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.083297 | 0.097605 | 0.8534 | 17.18% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.052128 | 0.059885 | 0.8705 | 14.88% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.120907 | 0.137265 | 0.8808 | 13.53% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.072671 | 0.082060 | 0.8856 | 12.92% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.073515 | 0.082649 | 0.8895 | 12.42% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005377 | 0.005996 | 0.8968 | 11.51% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012406 | 0.013758 | 0.9017 | 10.90% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.073383 | 0.081175 | 0.9040 | 10.62% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.074908 | 0.082805 | 0.9046 | 10.54% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.073342 | 0.080870 | 0.9069 | 10.26% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.060485 | 0.066547 | 0.9089 | 10.02% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.074660 | 0.082003 | 0.9105 | 9.84% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.040055 | 0.043860 | 0.9132 | 9.50% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.040027 | 0.043731 | 0.9153 | 9.25% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000070 | 0.000076 | 0.9211 | 8.57% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.121488 | 0.131880 | 0.9212 | 8.55% |
