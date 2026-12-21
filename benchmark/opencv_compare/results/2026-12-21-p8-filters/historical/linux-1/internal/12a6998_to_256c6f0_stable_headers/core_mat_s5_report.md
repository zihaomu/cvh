# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/12a6998_to_256c6f0_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-evidence/internal/12a6998_to_256c6f0_stable_headers/core_mat_s5_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `256c6f038302d424705adbb6770e4c8c30dc849e`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `42 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `42 / 716`
- Geomean speedup: `1.0075`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.515192 | 0.913730 | 0.5638 | 77.36% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.753397 | 1.327149 | 0.5677 | 76.16% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.983980 | 1.573234 | 0.6255 | 59.88% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.020745 | 1.497578 | 0.6816 | 46.71% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.508928 | 2.211678 | 0.6823 | 46.57% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000257 | 0.000375 | 0.6853 | 45.91% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.557444 | 0.809086 | 0.6890 | 45.14% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000257 | 0.000372 | 0.6909 | 44.75% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.517630 | 0.708207 | 0.7309 | 36.82% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000195 | 0.000262 | 0.7443 | 34.36% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.845841 | 1.111706 | 0.7608 | 31.43% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000259 | 0.000340 | 0.7618 | 31.27% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000259 | 0.000332 | 0.7801 | 28.19% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.834412 | 1.067534 | 0.7816 | 27.94% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000050 | 0.000063 | 0.7937 | 26.00% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.395450 | 1.725354 | 0.8088 | 23.64% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.403123 | 0.496882 | 0.8113 | 23.26% |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.496768 | 0.608667 | 0.8162 | 22.53% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.219770 | 1.474867 | 0.8270 | 20.91% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000574 | 0.000677 | 0.8479 | 17.94% |
