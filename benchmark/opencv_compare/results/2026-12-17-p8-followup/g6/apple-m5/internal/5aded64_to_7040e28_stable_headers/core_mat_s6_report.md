# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-arm-scan-evidence/internal/5aded64_to_7040e28_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-p8-arm-scan-evidence/internal/5aded64_to_7040e28_stable_headers/core_mat_s6_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `7040e282de9bc79eeb7238676467f12172df0dcd`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `70 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `70 / 716`
- Geomean speedup: `1.4097`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000021 | 0.7143 | 40.00% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.029812 | 0.040746 | 0.7317 | 36.68% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017175 | 0.023146 | 0.7420 | 34.77% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.184858 | 0.248171 | 0.7449 | 34.25% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000112 | 0.000150 | 0.7467 | 33.93% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.280648 | 0.369108 | 0.7603 | 31.52% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.196294 | 0.256398 | 0.7656 | 30.62% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.352883 | 1.742567 | 0.7764 | 28.80% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.417948 | 0.537792 | 0.7772 | 28.67% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.201633 | 0.255060 | 0.7905 | 26.50% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017179 | 0.021729 | 0.7906 | 26.49% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.117115 | 0.148129 | 0.7906 | 26.48% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.088329 | 0.111092 | 0.7951 | 25.77% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.156290 | 1.434725 | 0.8059 | 24.08% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000017 | 0.000021 | 0.8095 | 23.53% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.303792 | 0.373431 | 0.8135 | 22.92% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000102 | 0.000125 | 0.8160 | 22.55% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.210388 | 0.254296 | 0.8273 | 20.87% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.033031 | 0.039775 | 0.8304 | 20.42% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.028356 | 0.033540 | 0.8454 | 18.28% |
