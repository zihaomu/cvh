# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s2_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `19 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `19 / 716`
- Geomean speedup: `1.0145`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 2.238180 | 3.164502 | 0.7073 | 41.39% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.246209 | 0.296039 | 0.8317 | 20.24% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 2.508311 | 3.006623 | 0.8343 | 19.87% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.444188 | 0.518875 | 0.8561 | 16.81% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.173536 | 0.201187 | 0.8626 | 15.93% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.155184 | 0.177131 | 0.8761 | 14.14% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.711889 | 0.811844 | 0.8769 | 14.04% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 2.289587 | 2.599870 | 0.8807 | 13.55% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.195353 | 0.218896 | 0.8924 | 12.05% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006151 | 0.006886 | 0.8933 | 11.95% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.249803 | 0.279362 | 0.8942 | 11.83% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.238828 | 0.262927 | 0.9083 | 10.09% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=1920x1080C1, allocation_mode=reuse | 0.140025 | 0.153964 | 0.9095 | 9.95% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.003658 | 0.003996 | 0.9154 | 9.24% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000011 | 0.000012 | 0.9167 | 9.09% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.198478 | 0.216060 | 0.9186 | 8.86% |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=precomputed_workspace | 0.061305 | 0.066667 | 0.9196 | 8.75% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000012 | 0.000013 | 0.9231 | 8.33% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040399 | 0.043632 | 0.9259 | 8.00% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.358601 | 0.385642 | 0.9299 | 7.54% |
