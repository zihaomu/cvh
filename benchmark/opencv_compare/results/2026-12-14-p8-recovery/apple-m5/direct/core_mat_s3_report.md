# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s3_baseline.csv`
- Current CSV: `core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `53`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.1007`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000023 | 0.8261 | 21.05% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.058919 | 0.069506 | 0.8477 | 17.97% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000240 | 0.000283 | 0.8481 | 17.92% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000244 | 0.000283 | 0.8622 | 15.98% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009402 | 0.010885 | 0.8638 | 15.77% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000090 | 0.000104 | 0.8654 | 15.56% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.174229 | 0.201321 | 0.8654 | 15.55% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.772035 | 0.889363 | 0.8681 | 15.20% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.177298 | 0.203344 | 0.8719 | 14.69% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.177687 | 0.203321 | 0.8739 | 14.43% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.289175 | 0.330613 | 0.8747 | 14.33% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.108600 | 0.124054 | 0.8754 | 14.23% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.397260 | 0.453235 | 0.8765 | 14.09% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.059423 | 0.067729 | 0.8774 | 13.98% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.255165 | 0.290696 | 0.8778 | 13.92% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.393206 | 0.446335 | 0.8810 | 13.51% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.064121 | 0.072765 | 0.8812 | 13.48% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000083 | 0.000094 | 0.8830 | 13.25% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011048 | 0.012483 | 0.8850 | 12.99% |
