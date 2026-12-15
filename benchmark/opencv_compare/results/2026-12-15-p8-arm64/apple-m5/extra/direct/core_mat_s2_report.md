# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s2_baseline.csv`
- Current CSV: `core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `156`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.1424`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.410473 | 0.905612 | 0.4533 | 120.63% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.091390 | 0.176031 | 0.5192 | 92.62% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000054 | 0.000100 | 0.5400 | 85.19% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.394208 | 0.665102 | 0.5927 | 68.72% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.030788 | 0.050083 | 0.6147 | 62.67% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.340662 | 0.503485 | 0.6766 | 47.80% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.124673 | 0.173035 | 0.7205 | 38.79% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.354667 | 0.486402 | 0.7292 | 37.14% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=precompute | 0.002854 | 0.003846 | 0.7421 | 34.76% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.896792 | 1.197296 | 0.7490 | 33.51% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.674400 | 2.226192 | 0.7521 | 32.95% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 2.185500 | 2.867760 | 0.7621 | 31.22% |
| suite=core_mat, op=GEMM, variant=fp32_nt_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.330648 | 0.431671 | 0.7660 | 30.55% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.337788 | 0.440800 | 0.7663 | 30.50% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.906683 | 1.170644 | 0.7745 | 29.11% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.464046 | 0.596442 | 0.7780 | 28.53% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.140700 | 0.180750 | 0.7784 | 28.46% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.310727 | 0.399073 | 0.7786 | 28.43% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.001719 | 0.002198 | 0.7821 | 27.87% |
