# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/core_mat_s4_current.csv`
- Revisions: `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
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
- Geomean speedup: `1.0051`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000089 | 0.000156 | 0.5705 | 75.28% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 5.288342 | 7.995382 | 0.6614 | 51.19% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 5.519787 | 8.084169 | 0.6828 | 46.46% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.335611 | 0.458894 | 0.7313 | 36.73% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.333666 | 0.433449 | 0.7698 | 29.91% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.241342 | 0.303029 | 0.7964 | 25.56% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.394361 | 0.474650 | 0.8308 | 20.36% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.241579 | 0.282112 | 0.8563 | 16.78% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.520105 | 0.595701 | 0.8731 | 14.53% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.357461 | 0.402615 | 0.8878 | 12.63% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.245240 | 0.273413 | 0.8970 | 11.49% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000070 | 0.000078 | 0.8974 | 11.43% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000079 | 0.000087 | 0.9080 | 10.13% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=1920x1080C1, allocation_mode=reuse | 0.200281 | 0.220097 | 0.9100 | 9.89% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.237562 | 0.260614 | 0.9115 | 9.70% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.576995 | 0.632060 | 0.9129 | 9.54% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.122764 | 0.133972 | 0.9163 | 9.13% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000095 | 0.000103 | 0.9223 | 8.42% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.237568 | 0.256971 | 0.9245 | 8.17% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.332736 | 0.359470 | 0.9256 | 8.03% |
