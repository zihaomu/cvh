# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-arm-scan-evidence/internal/5aded64_to_7040e28_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-p8-arm-scan-evidence/internal/5aded64_to_7040e28_stable_headers/core_mat_s3_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `7040e282de9bc79eeb7238676467f12172df0dcd`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `100 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `100 / 716`
- Geomean speedup: `1.3602`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.018313 | 0.045696 | 0.4008 | 149.53% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.040146 | 0.062617 | 0.6411 | 55.97% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.970219 | 1.432808 | 0.6771 | 47.68% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.169669 | 0.247044 | 0.6868 | 45.60% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017177 | 0.022977 | 0.7476 | 33.77% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.953967 | 2.599906 | 0.7516 | 33.06% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.087850 | 0.114960 | 0.7642 | 30.86% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.386179 | 0.498317 | 0.7750 | 29.04% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.201760 | 0.257308 | 0.7841 | 27.53% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.117169 | 0.149023 | 0.7862 | 27.19% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.201685 | 0.255912 | 0.7881 | 26.89% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.029775 | 0.037717 | 0.7894 | 26.67% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.017221 | 0.021721 | 0.7928 | 26.13% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000023 | 0.000029 | 0.7931 | 26.09% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.276575 | 0.343656 | 0.8048 | 24.25% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000017 | 0.000021 | 0.8095 | 23.53% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.064429 | 0.079385 | 0.8116 | 23.21% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.349621 | 1.659492 | 0.8133 | 22.96% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001273 | 0.001556 | 0.8181 | 22.23% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.018979 | 0.023167 | 0.8192 | 22.07% |
