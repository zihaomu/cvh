# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/57a4df8_to_898c8e0_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `20`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0302`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.591719 | 0.813204 | 0.7276 | 37.43% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.003551 | 0.004411 | 0.8050 | 24.22% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.008176 | 0.010097 | 0.8097 | 23.50% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.933430 | 1.135937 | 0.8217 | 21.69% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001097 | 0.001303 | 0.8419 | 18.78% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precompute | 0.004364 | 0.005000 | 0.8728 | 14.57% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.009933 | 0.011342 | 0.8758 | 14.19% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.019792 | 0.022594 | 0.8760 | 14.16% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000116 | 0.000128 | 0.9062 | 10.34% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.031783 | 0.034981 | 0.9086 | 10.06% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.692303 | 1.855216 | 0.9122 | 9.63% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 6.502777 | 7.110698 | 0.9145 | 9.35% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.006103 | 0.006658 | 0.9166 | 9.09% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 5.863051 | 6.394733 | 0.9169 | 9.07% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.010428 | 0.011371 | 0.9171 | 9.04% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.008615 | 0.009386 | 0.9179 | 8.95% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.003015 | 0.003284 | 0.9181 | 8.92% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.081547 | 0.088365 | 0.9228 | 8.36% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.335969 | 0.364037 | 0.9229 | 8.35% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000168 | 0.000182 | 0.9231 | 8.33% |
