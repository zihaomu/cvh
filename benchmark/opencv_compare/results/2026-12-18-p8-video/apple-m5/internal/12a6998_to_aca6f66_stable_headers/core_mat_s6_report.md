# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-video-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-p8-video-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s6_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `aca6f6624a9b8d27f58e367f6657359702945b96`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `62 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `62 / 716`
- Geomean speedup: `1.0073`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008519 | 0.015769 | 0.5402 | 85.10% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.043865 | 0.067733 | 0.6476 | 54.41% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.510000 | 0.691171 | 0.7379 | 35.52% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 2.719631 | 3.582948 | 0.7590 | 31.74% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.952665 | 2.560708 | 0.7625 | 31.14% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.497569 | 0.648117 | 0.7677 | 30.26% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.204165 | 0.264204 | 0.7728 | 29.41% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.497140 | 0.640300 | 0.7764 | 28.80% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.084208 | 0.108160 | 0.7786 | 28.44% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.075744 | 0.097154 | 0.7796 | 28.27% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.280660 | 0.359860 | 0.7799 | 28.22% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.405392 | 0.518146 | 0.7824 | 27.81% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.075298 | 0.096177 | 0.7829 | 27.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.084892 | 0.107767 | 0.7877 | 26.95% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.408465 | 1.760712 | 0.7999 | 25.01% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.415877 | 1.756465 | 0.8061 | 24.05% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.292137 | 0.357571 | 0.8170 | 22.40% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.117900 | 0.143848 | 0.8196 | 22.01% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.104698 | 0.127156 | 0.8234 | 21.45% |
