# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `40 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `40 / 716`
- Geomean speedup: `1.0149`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | avx2 |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | opencv_ui | avx2 |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | avx2 |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | opencv_ui | avx2 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009123 | 0.024889 | 0.3665 | 172.82% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.071685 | 0.145799 | 0.4917 | 103.39% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.194170 | 0.356471 | 0.5447 | 83.59% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.052100 | 0.087650 | 0.5944 | 68.23% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.061360 | 0.102998 | 0.5957 | 67.86% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.005889 | 0.009449 | 0.6232 | 60.45% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016520 | 0.024339 | 0.6787 | 47.33% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.005798 | 0.008450 | 0.6862 | 45.74% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.577204 | 0.827435 | 0.6976 | 43.35% |
| suite=core_mat, op=MEAN, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.061082 | 0.082211 | 0.7430 | 34.59% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.145048 | 0.188306 | 0.7703 | 29.82% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.358341 | 0.461944 | 0.7757 | 28.91% |
| suite=core_mat, op=INSERT_CHANNEL, variant=channel_0_to_last, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.160346 | 0.203219 | 0.7890 | 26.74% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.100568 | 0.126081 | 0.7976 | 25.37% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016597 | 0.020600 | 0.8057 | 24.12% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=recreate | 0.118848 | 0.145401 | 0.8174 | 22.34% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.177901 | 0.214330 | 0.8300 | 20.48% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.115672 | 0.137166 | 0.8433 | 18.58% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.061861 | 0.073215 | 0.8449 | 18.35% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000163 | 0.000187 | 0.8717 | 14.72% |
