# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s4_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `aca6f6624a9b8d27f58e367f6657359702945b96`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `10 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `10 / 716`
- Geomean speedup: `1.0005`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.092038 | 0.129705 | 0.7096 | 40.93% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.330474 | 0.387866 | 0.8520 | 17.37% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.500419 | 0.579138 | 0.8641 | 15.73% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=1920x1080C3, allocation_mode=reuse | 0.151495 | 0.175235 | 0.8645 | 15.67% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005473 | 0.006174 | 0.8865 | 12.81% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.043049 | 0.046979 | 0.9163 | 9.13% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005444 | 0.005923 | 0.9191 | 8.80% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.013831 | 0.015010 | 0.9215 | 8.52% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.047018 | 0.050919 | 0.9234 | 8.30% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.047632 | 0.051068 | 0.9327 | 7.21% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.447451 | 0.476507 | 0.9390 | 6.49% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000199 | 0.000211 | 0.9431 | 6.03% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.483329 | 0.509223 | 0.9491 | 5.36% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011614 | 0.012230 | 0.9496 | 5.30% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.029983 | 0.031552 | 0.9503 | 5.23% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.049118 | 0.051618 | 0.9516 | 5.09% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.016100 | 0.016894 | 0.9530 | 4.93% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000193 | 0.000202 | 0.9554 | 4.66% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.340799 | 0.356404 | 0.9562 | 4.58% |
