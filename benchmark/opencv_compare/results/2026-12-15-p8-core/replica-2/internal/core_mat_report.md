# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_a3b06a7_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_a3b06a7_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `11`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3506`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000283 | 0.000379 | 0.7467 | 33.92% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000059 | 0.000068 | 0.8676 | 15.25% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precompute | 0.004166 | 0.004768 | 0.8737 | 14.45% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.082654 | 0.093221 | 0.8866 | 12.78% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.022297 | 0.024900 | 0.8955 | 11.67% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.313171 | 0.344984 | 0.9078 | 10.16% |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=packed_b | 0.024138 | 0.026555 | 0.9090 | 10.01% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.068725 | 0.075558 | 0.9096 | 9.94% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.312875 | 0.341967 | 0.9149 | 9.30% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.030895 | 0.033750 | 0.9154 | 9.24% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.015625 | 0.016928 | 0.9230 | 8.34% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000066 | 0.000071 | 0.9296 | 7.58% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.022035 | 0.023626 | 0.9327 | 7.22% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016102 | 0.017111 | 0.9410 | 6.27% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000064 | 0.000068 | 0.9412 | 6.25% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000064 | 0.000068 | 0.9412 | 6.25% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.009957 | 0.010564 | 0.9425 | 6.10% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000066 | 0.000070 | 0.9429 | 6.06% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000134 | 0.000142 | 0.9437 | 5.97% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.039881 | 0.042232 | 0.9443 | 5.90% |
