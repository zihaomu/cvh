# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_4e86ab1_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_4e86ab1_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `34`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2979`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=GEMM, variant=fp32_nt_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.145809 | 0.244555 | 0.5962 | 67.72% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.019864 | 0.032926 | 0.6033 | 65.76% |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=packed_b | 0.020352 | 0.031925 | 0.6375 | 56.86% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precompute | 0.005208 | 0.008025 | 0.6490 | 54.09% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010302 | 0.014451 | 0.7129 | 40.27% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=640x480C3, allocation_mode=reuse | 0.029369 | 0.041194 | 0.7129 | 40.26% |
| suite=core_mat, op=GEMM, variant=fp32_nt_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.041035 | 0.053500 | 0.7670 | 30.38% |
| suite=core_mat, op=RANDU, variant=C1, depth=CV_8U, channels=1, layout=roi, shape=320x240, allocation_mode=reuse | 0.143409 | 0.180373 | 0.7951 | 25.78% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008056 | 0.009938 | 0.8106 | 23.36% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.013356 | 0.016149 | 0.8270 | 20.91% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.006281 | 0.007591 | 0.8274 | 20.86% |
| suite=core_mat, op=PERSPECTIVE_TRANSFORM, variant=F32_C3, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.017187 | 0.020639 | 0.8327 | 20.08% |
| suite=core_mat, op=TRANSFORM, variant=F32_C3_TO_C4, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.015210 | 0.018244 | 0.8337 | 19.95% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000053 | 0.000063 | 0.8413 | 18.87% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000052 | 0.000061 | 0.8525 | 17.31% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000053 | 0.000062 | 0.8548 | 16.98% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010834 | 0.012548 | 0.8634 | 15.82% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.027856 | 0.032047 | 0.8692 | 15.05% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008232 | 0.009374 | 0.8782 | 13.87% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.028516 | 0.032414 | 0.8797 | 13.67% |
