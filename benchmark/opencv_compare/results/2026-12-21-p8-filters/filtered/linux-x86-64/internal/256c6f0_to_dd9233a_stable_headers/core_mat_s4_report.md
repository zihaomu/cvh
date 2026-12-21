# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s4_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `29 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `29 / 716`
- Geomean speedup: `0.9987`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.064504 | 0.080839 | 0.7979 | 25.32% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000077 | 0.000096 | 0.8021 | 24.68% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.028387 | 0.033572 | 0.8456 | 18.27% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.028959 | 0.033545 | 0.8633 | 15.84% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.019256 | 0.021891 | 0.8796 | 13.68% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.041138 | 0.046740 | 0.8801 | 13.62% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.031923 | 0.036207 | 0.8817 | 13.42% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043780 | 0.049199 | 0.8899 | 12.38% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043614 | 0.048836 | 0.8931 | 11.97% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043471 | 0.048655 | 0.8935 | 11.93% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043547 | 0.048581 | 0.8964 | 11.56% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043832 | 0.048838 | 0.8975 | 11.42% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.037419 | 0.041478 | 0.9021 | 10.85% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005815 | 0.006441 | 0.9028 | 10.77% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.043703 | 0.048282 | 0.9052 | 10.48% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044479 | 0.049101 | 0.9059 | 10.39% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.007665 | 0.008456 | 0.9065 | 10.32% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.043705 | 0.048165 | 0.9074 | 10.20% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.037733 | 0.041565 | 0.9078 | 10.16% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.037508 | 0.041288 | 0.9084 | 10.08% |
