# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s6_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `26 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `26 / 716`
- Geomean speedup: `1.0078`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.196721 | 0.320475 | 0.6138 | 62.91% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.150521 | 0.200552 | 0.7505 | 33.24% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.002589 | 0.003225 | 0.8028 | 24.57% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.028159 | 0.034801 | 0.8091 | 23.59% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.035804 | 0.044094 | 0.8120 | 23.15% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.028175 | 0.033840 | 0.8326 | 20.11% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.055379 | 0.066135 | 0.8374 | 19.42% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.035585 | 0.042475 | 0.8378 | 19.36% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.069081 | 0.081808 | 0.8444 | 18.42% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.166160 | 0.192297 | 0.8641 | 15.73% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.553611 | 0.635975 | 0.8705 | 14.88% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.271244 | 0.310974 | 0.8722 | 14.65% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.004399 | 0.005005 | 0.8789 | 13.78% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000022 | 0.000025 | 0.8800 | 13.64% |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.062436 | 0.070350 | 0.8875 | 12.68% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.024634 | 0.027544 | 0.8944 | 11.81% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.004480 | 0.004991 | 0.8976 | 11.41% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.461051 | 0.511993 | 0.9005 | 11.05% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.024927 | 0.027544 | 0.9050 | 10.50% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.004474 | 0.004928 | 0.9079 | 10.15% |
