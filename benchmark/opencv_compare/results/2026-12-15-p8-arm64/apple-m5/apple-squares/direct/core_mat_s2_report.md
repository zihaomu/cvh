# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s2_baseline.csv`
- Current CSV: `core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `64`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0084`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000017 | 0.000027 | 0.6296 | 58.82% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000048 | 0.000063 | 0.7619 | 31.25% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.078613 | 0.101212 | 0.7767 | 28.75% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000015 | 0.000019 | 0.7895 | 26.67% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.000046 | 0.000058 | 0.7931 | 26.09% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010404 | 0.013069 | 0.7961 | 25.62% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000048 | 0.000060 | 0.8000 | 25.00% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000023 | 0.8261 | 21.05% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000075 | 0.000090 | 0.8333 | 20.00% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.082200 | 0.096090 | 0.8554 | 16.90% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.104942 | 0.121204 | 0.8658 | 15.50% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=1920x1080C1, allocation_mode=reuse | 0.129756 | 0.148554 | 0.8735 | 14.49% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.071300 | 0.081042 | 0.8798 | 13.66% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000129 | 0.000146 | 0.8836 | 13.18% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000046 | 0.000052 | 0.8846 | 13.04% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010415 | 0.011754 | 0.8861 | 12.86% |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 10.363119 | 11.651587 | 0.8894 | 12.43% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.038071 | 0.042704 | 0.8915 | 12.17% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010423 | 0.011673 | 0.8929 | 11.99% |
