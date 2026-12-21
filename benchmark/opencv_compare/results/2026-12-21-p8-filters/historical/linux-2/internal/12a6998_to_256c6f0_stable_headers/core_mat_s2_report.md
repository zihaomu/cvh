# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/12a6998_to_256c6f0_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/12a6998_to_256c6f0_stable_headers/core_mat_s2_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `256c6f038302d424705adbb6770e4c8c30dc849e`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `15 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `15 / 716`
- Geomean speedup: `0.9985`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.441456 | 0.690573 | 0.6393 | 56.43% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 4.171767 | 5.469882 | 0.7627 | 31.12% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.095624 | 0.122788 | 0.7788 | 28.41% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.311490 | 0.385712 | 0.8076 | 23.83% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.394319 | 0.479426 | 0.8225 | 21.58% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042282 | 0.050176 | 0.8427 | 18.67% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.329505 | 0.385484 | 0.8548 | 16.99% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.440130 | 0.505154 | 0.8713 | 14.77% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.322116 | 0.368721 | 0.8736 | 14.47% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.472861 | 0.538430 | 0.8782 | 13.87% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.209888 | 0.234779 | 0.8940 | 11.86% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.289754 | 0.319243 | 0.9076 | 10.18% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.318548 | 0.350277 | 0.9094 | 9.96% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.330307 | 0.359036 | 0.9200 | 8.70% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.217305 | 0.233765 | 0.9296 | 7.57% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.211646 | 0.226752 | 0.9334 | 7.14% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.213836 | 0.229077 | 0.9335 | 7.13% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.440702 | 0.471623 | 0.9344 | 7.02% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.212025 | 0.226317 | 0.9368 | 6.74% |
