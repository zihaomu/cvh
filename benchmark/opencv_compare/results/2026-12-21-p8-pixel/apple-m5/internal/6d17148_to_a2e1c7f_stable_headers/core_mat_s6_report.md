# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-pixel-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-p8-pixel-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s6_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `136 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `136 / 716`
- Geomean speedup: `0.9828`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.277037 | 0.685290 | 0.4043 | 147.36% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.092556 | 0.218402 | 0.4238 | 135.97% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.262273 | 0.582908 | 0.4499 | 122.25% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.201058 | 0.342379 | 0.5872 | 70.29% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.356596 | 0.590933 | 0.6034 | 65.71% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.774556 | 1.280156 | 0.6050 | 65.28% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.349629 | 0.562904 | 0.6211 | 61.00% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.276704 | 0.440971 | 0.6275 | 59.37% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.155060 | 0.241656 | 0.6417 | 55.85% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.371800 | 0.553544 | 0.6717 | 48.88% |
| suite=core_mat, op=EXP, variant=f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.153815 | 1.713000 | 0.6736 | 48.46% |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.022717 | 0.033567 | 0.6768 | 47.76% |
| suite=core_mat, op=SQRT, variant=positive_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.280515 | 0.406433 | 0.6902 | 44.89% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.545765 | 0.780248 | 0.6995 | 42.96% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.030629 | 0.043335 | 0.7068 | 41.48% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.544385 | 0.768398 | 0.7085 | 41.15% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.235217 | 0.330354 | 0.7120 | 40.45% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.324329 | 0.451727 | 0.7180 | 39.28% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.004760 | 0.006619 | 0.7191 | 39.05% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.114798 | 0.159250 | 0.7209 | 38.72% |
