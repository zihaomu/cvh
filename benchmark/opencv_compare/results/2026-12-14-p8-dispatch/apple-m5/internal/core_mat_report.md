# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-dispatch-evidence/internal/5aded64_to_8bcf50b_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-p8-dispatch-evidence/internal/5aded64_to_8bcf50b_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `202`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2833`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.017350 | 0.030138 | 0.5757 | 73.71% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.111035 | 0.181975 | 0.6102 | 63.89% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000094 | 0.000146 | 0.6438 | 55.32% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.074490 | 0.112521 | 0.6620 | 51.06% |
| suite=core_mat, op=SQRT, variant=positive_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.281338 | 0.421675 | 0.6672 | 49.88% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.020850 | 0.030875 | 0.6753 | 48.08% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.231423 | 0.335956 | 0.6888 | 45.17% |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precomputed_workspace | 0.895423 | 1.291587 | 0.6933 | 44.24% |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | 0.267602 | 0.382650 | 0.6993 | 42.99% |
| suite=core_mat, op=GEMM, variant=fp32_nt_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.288808 | 0.412608 | 0.7000 | 42.87% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010308 | 0.014725 | 0.7000 | 42.85% |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 0.358302 | 0.511412 | 0.7006 | 42.73% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.011190 | 0.015954 | 0.7014 | 42.57% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.273979 | 0.383521 | 0.7144 | 39.98% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.203081 | 0.283750 | 0.7157 | 39.72% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.796952 | 1.100692 | 0.7240 | 38.11% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.166733 | 0.228965 | 0.7282 | 37.32% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.001596 | 0.002179 | 0.7324 | 36.53% |
| suite=core_mat, op=RANDU, variant=C1, depth=CV_8U, channels=1, layout=roi, shape=320x240, allocation_mode=reuse | 0.115115 | 0.156817 | 0.7341 | 36.23% |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=packed_b | 0.032752 | 0.044544 | 0.7353 | 36.00% |
