# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/256c6f0_to_3e5687b_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/256c6f0_to_3e5687b_stable_headers/core_mat_s2_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `16 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `16 / 716`
- Geomean speedup: `0.9986`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.396351 | 1.033328 | 0.3836 | 160.71% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.010750 | 0.018764 | 0.5729 | 74.55% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009180 | 0.011806 | 0.7776 | 28.61% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005050 | 0.006491 | 0.7780 | 28.53% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012128 | 0.015517 | 0.7816 | 27.94% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012153 | 0.015404 | 0.7890 | 26.75% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009829 | 0.011697 | 0.8403 | 19.00% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.026965 | 0.031559 | 0.8544 | 17.04% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.029719 | 0.033333 | 0.8916 | 12.16% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000018 | 0.000020 | 0.9000 | 11.11% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.043291 | 0.047726 | 0.9071 | 10.24% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.078638 | 0.086000 | 0.9144 | 9.36% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000576 | 0.000629 | 0.9157 | 9.20% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000568 | 0.000619 | 0.9176 | 8.98% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.027352 | 0.029581 | 0.9246 | 8.15% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.027699 | 0.029921 | 0.9257 | 8.02% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 4.289162 | 4.613849 | 0.9296 | 7.57% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000568 | 0.000609 | 0.9327 | 7.22% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.052548 | 0.056146 | 0.9359 | 6.85% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=640x480C3, allocation_mode=reuse | 0.029318 | 0.031223 | 0.9390 | 6.50% |
