# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_ddbd529_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_ddbd529_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `31`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2862`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000184 | 0.000227 | 0.8106 | 23.37% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.090845 | 0.106387 | 0.8539 | 17.11% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.090915 | 0.106215 | 0.8560 | 16.83% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.027150 | 0.031673 | 0.8572 | 16.66% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.264144 | 0.305125 | 0.8657 | 15.51% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.263755 | 0.303877 | 0.8680 | 15.21% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.027252 | 0.031051 | 0.8777 | 13.94% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.043656 | 0.049114 | 0.8889 | 12.50% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=precompute | 0.003150 | 0.003529 | 0.8926 | 12.03% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 4.208923 | 4.714783 | 0.8927 | 12.02% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.048145 | 0.053655 | 0.8973 | 11.44% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=recreate | 0.037516 | 0.041549 | 0.9029 | 10.75% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.056581 | 0.062377 | 0.9071 | 10.24% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.582698 | 0.640894 | 0.9092 | 9.99% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000062 | 0.000068 | 0.9118 | 9.68% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000062 | 0.000068 | 0.9118 | 9.68% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000063 | 0.000069 | 0.9130 | 9.52% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000063 | 0.000069 | 0.9130 | 9.52% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.120304 | 0.131419 | 0.9154 | 9.24% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.074471 | 0.081233 | 0.9168 | 9.08% |
