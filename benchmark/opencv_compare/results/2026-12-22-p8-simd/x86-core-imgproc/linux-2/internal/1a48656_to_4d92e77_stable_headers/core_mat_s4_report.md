# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/1a48656_to_4d92e77_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-evidence/internal/1a48656_to_4d92e77_stable_headers/core_mat_s4_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `4d92e776af0ccb9da00aca7f0720a2f928c60e74`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `17 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `17 / 716`
- Geomean speedup: `1.0007`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011688 | 0.014204 | 0.8229 | 21.53% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006287 | 0.007541 | 0.8337 | 19.95% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006714 | 0.007915 | 0.8483 | 17.89% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.238889 | 0.272104 | 0.8779 | 13.90% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.239494 | 0.272209 | 0.8798 | 13.66% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.240496 | 0.272836 | 0.8815 | 13.45% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.241525 | 0.273715 | 0.8824 | 13.33% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.080075 | 0.090440 | 0.8854 | 12.94% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.080095 | 0.090125 | 0.8887 | 12.52% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.080361 | 0.090336 | 0.8896 | 12.41% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.080441 | 0.090248 | 0.8913 | 12.19% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.017743 | 0.019903 | 0.8915 | 12.17% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006043 | 0.006733 | 0.8975 | 11.42% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.003343 | 0.003691 | 0.9057 | 10.41% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.051017 | 0.056261 | 0.9068 | 10.28% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000218 | 0.000237 | 0.9198 | 8.72% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.314221 | 0.340416 | 0.9231 | 8.34% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.032408 | 0.034743 | 0.9328 | 7.21% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.052151 | 0.055652 | 0.9371 | 6.71% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.015785 | 0.016795 | 0.9399 | 6.40% |
