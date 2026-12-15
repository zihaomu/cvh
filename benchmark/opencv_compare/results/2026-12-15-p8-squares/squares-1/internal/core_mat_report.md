# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `35`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0312`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000083 | 0.000137 | 0.6058 | 65.06% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 6.466962 | 9.917500 | 0.6521 | 53.36% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 7.159333 | 10.642847 | 0.6727 | 48.66% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.740821 | 2.323288 | 0.7493 | 33.46% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.835660 | 2.377746 | 0.7720 | 29.53% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000233 | 0.000297 | 0.7845 | 27.47% |
| suite=core_mat, op=TRANSFORM, variant=F32_C3_TO_C4, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.014839 | 0.018819 | 0.7885 | 26.82% |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011538 | 0.014413 | 0.8005 | 24.92% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006697 | 0.008163 | 0.8204 | 21.89% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.320123 | 0.387794 | 0.8255 | 21.14% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006222 | 0.007503 | 0.8293 | 20.59% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.960822 | 1.144706 | 0.8394 | 19.14% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.053679 | 0.063932 | 0.8396 | 19.10% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016285 | 0.019287 | 0.8444 | 18.43% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011544 | 0.013571 | 0.8506 | 17.56% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000467 | 0.000549 | 0.8506 | 17.56% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001112 | 0.001299 | 0.8560 | 16.82% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.666825 | 0.778323 | 0.8567 | 16.72% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.083284 | 0.096112 | 0.8665 | 15.40% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.005025 | 0.005766 | 0.8715 | 14.75% |
