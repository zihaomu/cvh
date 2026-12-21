# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/core_mat_s3_current.csv`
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
- Geomean speedup: `0.9995`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 4.313618 | 7.306431 | 0.5904 | 69.38% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 5.103757 | 8.035655 | 0.6351 | 57.45% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000160 | 0.000233 | 0.6867 | 45.62% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.093444 | 0.128602 | 0.7266 | 37.62% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.039868 | 0.053476 | 0.7455 | 34.13% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.040107 | 0.053042 | 0.7561 | 32.25% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.048206 | 0.063653 | 0.7573 | 32.04% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.048202 | 0.063630 | 0.7575 | 32.01% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.041904 | 0.054787 | 0.7649 | 30.74% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000197 | 0.000247 | 0.7976 | 25.38% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000195 | 0.000242 | 0.8058 | 24.10% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040288 | 0.049706 | 0.8105 | 23.38% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.239979 | 0.295533 | 0.8120 | 23.15% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.297618 | 0.332203 | 0.8959 | 11.62% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.550566 | 0.614226 | 0.8964 | 11.56% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.297902 | 0.331732 | 0.8980 | 11.36% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.613241 | 0.678154 | 0.9043 | 10.59% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042932 | 0.047090 | 0.9117 | 9.69% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.041741 | 0.045457 | 0.9183 | 8.90% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.237780 | 0.258063 | 0.9214 | 8.53% |
