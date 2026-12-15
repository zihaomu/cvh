# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_898c8e0_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_898c8e0_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `14`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3872`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000119 | 0.000182 | 0.6538 | 52.94% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000120 | 0.000180 | 0.6667 | 50.00% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000120 | 0.000179 | 0.6704 | 49.17% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000121 | 0.000179 | 0.6760 | 47.93% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.014280 | 0.020117 | 0.7098 | 40.88% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 2.266674 | 2.681311 | 0.8454 | 18.29% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.073476 | 1.192949 | 0.8999 | 11.13% |
| suite=core_mat, op=PERSPECTIVE_TRANSFORM, variant=F32_C3, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.019303 | 0.021145 | 0.9129 | 9.54% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000064 | 0.000070 | 0.9143 | 9.38% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 7.674775 | 8.309440 | 0.9236 | 8.27% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011027 | 0.011935 | 0.9239 | 8.23% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000098 | 0.000106 | 0.9245 | 8.16% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.571366 | 1.699205 | 0.9248 | 8.14% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.080196 | 1.167433 | 0.9253 | 8.08% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000395 | 0.000426 | 0.9272 | 7.85% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.034177 | 0.036852 | 0.9274 | 7.83% |
| suite=core_mat, op=TRANSFORM, variant=F32_C3_TO_C4, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.015558 | 0.016769 | 0.9278 | 7.78% |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precomputed_workspace | 0.074388 | 0.080104 | 0.9286 | 7.68% |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_32F, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 1.373660 | 1.477157 | 0.9299 | 7.53% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 24.796007 | 26.660420 | 0.9301 | 7.52% |
