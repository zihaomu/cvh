# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `45 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `45 / 716`
- Geomean speedup: `0.9955`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000068 | 0.000129 | 0.5271 | 89.71% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.005559 | 0.007363 | 0.7550 | 32.45% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.138465 | 0.177732 | 0.7791 | 28.36% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.138117 | 0.176268 | 0.7836 | 27.62% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.139573 | 0.177879 | 0.7847 | 27.45% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.138190 | 0.175864 | 0.7858 | 27.26% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.123427 | 0.154830 | 0.7972 | 25.44% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.220446 | 0.275483 | 0.8002 | 24.97% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.123425 | 0.153380 | 0.8047 | 24.27% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.148204 | 0.182658 | 0.8114 | 23.25% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032896 | 0.039150 | 0.8403 | 19.01% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032690 | 0.038889 | 0.8406 | 18.96% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032931 | 0.038990 | 0.8446 | 18.40% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000011 | 0.000013 | 0.8462 | 18.18% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.104200 | 0.120656 | 0.8636 | 15.79% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.092477 | 0.106995 | 0.8643 | 15.70% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.103963 | 0.119987 | 0.8665 | 15.41% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000059 | 0.000067 | 0.8806 | 13.56% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.070826 | 0.080315 | 0.8819 | 13.40% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.004154 | 0.004681 | 0.8874 | 12.69% |
