# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/core_mat_s5_current.csv`
- Revisions: `dd9233a476e5d4eb3b17660e31b12efd84058ebf` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `9 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `9 / 716`
- Geomean speedup: `1.0023`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000050 | 0.000129 | 0.3876 | 158.00% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000155 | 0.000242 | 0.6405 | 56.13% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000163 | 0.000234 | 0.6966 | 43.56% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000165 | 0.000229 | 0.7205 | 38.79% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000078 | 0.000099 | 0.7879 | 26.92% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000141 | 0.000158 | 0.8924 | 12.06% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000045 | 0.000050 | 0.9000 | 11.11% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000149 | 0.000163 | 0.9141 | 9.40% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.031500 | 0.034226 | 0.9204 | 8.65% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000439 | 0.000472 | 0.9301 | 7.52% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000440 | 0.000472 | 0.9322 | 7.27% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008428 | 0.009029 | 0.9334 | 7.13% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000312 | 0.000334 | 0.9341 | 7.05% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.559376 | 0.598605 | 0.9345 | 7.01% |
| suite=core_mat, op=POW, variant=power_1_75_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.509710 | 0.543794 | 0.9373 | 6.69% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000048 | 0.000051 | 0.9412 | 6.25% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000097 | 0.000103 | 0.9417 | 6.19% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000446 | 0.000473 | 0.9429 | 6.05% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.013882 | 0.014682 | 0.9455 | 5.76% |
| suite=core_mat, op=LOG, variant=positive_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.228183 | 0.241274 | 0.9457 | 5.74% |
