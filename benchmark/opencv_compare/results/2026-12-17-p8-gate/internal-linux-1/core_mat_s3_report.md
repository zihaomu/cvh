# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/core_mat_s3_current.csv`
- Revisions: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1` → `21e49d76cf6e0156f7ac95f43db1ffc613289d9d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `28 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `28 / 716`
- Geomean speedup: `0.9986`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000018 | 0.000067 | 0.2687 | 272.22% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000148 | 0.000228 | 0.6491 | 54.05% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.004471 | 0.006481 | 0.6899 | 44.96% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000052 | 0.000070 | 0.7429 | 34.62% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.023433 | 0.030288 | 0.7737 | 29.25% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.023968 | 0.030087 | 0.7966 | 25.53% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.025104 | 0.030590 | 0.8207 | 21.85% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010727 | 0.012736 | 0.8423 | 18.73% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000092 | 0.000108 | 0.8519 | 17.39% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.023809 | 0.027742 | 0.8582 | 16.52% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.032429 | 0.037745 | 0.8592 | 16.39% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.032392 | 0.037696 | 0.8593 | 16.37% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043855 | 0.050362 | 0.8708 | 14.84% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044546 | 0.050906 | 0.8751 | 14.28% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044030 | 0.050260 | 0.8760 | 14.15% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.036325 | 0.041421 | 0.8770 | 14.03% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044676 | 0.050942 | 0.8770 | 14.03% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.036525 | 0.041469 | 0.8808 | 13.54% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044873 | 0.050806 | 0.8832 | 13.22% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.024535 | 0.027697 | 0.8858 | 12.89% |
