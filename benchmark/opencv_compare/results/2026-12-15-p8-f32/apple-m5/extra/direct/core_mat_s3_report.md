# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s3_baseline.csv`
- Current CSV: `core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `20`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0272`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=CONVERT_SCALE_ABS, variant=alpha_1_25_beta_3, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000529 | 0.000706 | 0.7493 | 33.46% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 2.145198 | 2.833448 | 0.7571 | 32.08% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 5.818844 | 7.356556 | 0.7910 | 26.43% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 4.609708 | 5.361227 | 0.8598 | 16.30% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000204 | 0.000235 | 0.8681 | 15.20% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000035 | 0.000040 | 0.8750 | 14.29% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000087 | 0.000098 | 0.8878 | 12.64% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.118952 | 0.133356 | 0.8920 | 12.11% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000021 | 0.9048 | 10.53% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000019 | 0.000021 | 0.9048 | 10.53% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000292 | 0.000321 | 0.9097 | 9.93% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000273 | 0.000300 | 0.9100 | 9.89% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000021 | 0.000023 | 0.9130 | 9.52% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000063 | 0.000069 | 0.9130 | 9.52% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000540 | 0.000585 | 0.9231 | 8.33% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000060 | 0.000065 | 0.9231 | 8.33% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000073 | 0.000079 | 0.9241 | 8.22% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000427 | 0.000462 | 0.9242 | 8.20% |
