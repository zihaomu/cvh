# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s6_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `aca6f6624a9b8d27f58e367f6657359702945b96`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `13 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `13 / 716`
- Geomean speedup: `1.0053`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000044 | 0.000082 | 0.5366 | 86.36% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.106197 | 0.194952 | 0.5447 | 83.58% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.718694 | 1.316311 | 0.5460 | 83.15% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.719583 | 1.317411 | 0.5462 | 83.08% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.106594 | 0.194741 | 0.5474 | 82.69% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000049 | 0.000087 | 0.5632 | 77.55% |
| suite=core_mat, op=REDUCE_ARG_MAX, variant=axis_0_last, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.086828 | 0.111019 | 0.7821 | 27.86% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042020 | 0.049764 | 0.8444 | 18.43% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.013632 | 0.015586 | 0.8746 | 14.33% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.145669 | 0.165580 | 0.8797 | 13.67% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000202 | 0.000226 | 0.8938 | 11.88% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000219 | 0.000242 | 0.9050 | 10.50% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042028 | 0.045823 | 0.9172 | 9.03% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042880 | 0.046010 | 0.9320 | 7.30% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.106644 | 0.114385 | 0.9323 | 7.26% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000016 | 0.9375 | 6.67% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000191 | 0.000203 | 0.9409 | 6.28% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.107438 | 0.114001 | 0.9424 | 6.11% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009093 | 0.009641 | 0.9432 | 6.03% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.046406 | 0.049153 | 0.9441 | 5.92% |
