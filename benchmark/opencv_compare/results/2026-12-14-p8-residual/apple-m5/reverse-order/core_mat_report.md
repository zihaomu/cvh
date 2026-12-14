# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_baseline.csv`
- Current CSV: `core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `10`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `2.1287`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precomputed_workspace | 0.121710 | 0.144183 | 0.8441 | 18.46% |
| suite=core_mat, op=GEMM, variant=fp32_nt_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=recreate | 0.071096 | 0.082079 | 0.8662 | 15.45% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precompute | 0.009873 | 0.011079 | 0.8911 | 12.22% |
| suite=core_mat, op=GEMM, variant=fp32_nt_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.052146 | 0.058510 | 0.8912 | 12.20% |
| suite=core_mat, op=GEMM, variant=fp32_nt_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.068102 | 0.076044 | 0.8956 | 11.66% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.003110 | 0.003438 | 0.9046 | 10.55% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.760900 | 1.941758 | 0.9069 | 10.27% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.067171 | 0.073996 | 0.9078 | 10.16% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.137856 | 0.149696 | 0.9209 | 8.59% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.532058 | 0.576619 | 0.9227 | 8.38% |
| suite=core_mat, op=RANDN, variant=C3, depth=CV_32F, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 2.202640 | 2.360469 | 0.9331 | 7.17% |
| suite=core_mat, op=PERSPECTIVE_TRANSFORM, variant=F32_C3, depth=CV_32F, channels=3, layout=continuous, shape=4096x1, allocation_mode=reuse | 0.016890 | 0.017423 | 0.9694 | 3.16% |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_32F, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 0.658615 | 0.659717 | 0.9983 | 0.17% |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precomputed_workspace | 1.714358 | 1.711404 | 1.0017 | -0.17% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.175935 | 1.165227 | 1.0092 | -0.91% |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | 0.509156 | 0.502494 | 1.0133 | -1.31% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.019900 | 0.019585 | 1.0161 | -1.58% |
| suite=core_mat, op=GEMM, variant=fp32_nt_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.547610 | 0.535648 | 1.0223 | -2.18% |
| suite=core_mat, op=RANDN, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 2.638392 | 2.503552 | 1.0539 | -5.11% |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 0.894223 | 0.846204 | 1.0567 | -5.37% |
