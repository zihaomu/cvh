# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_s3_baseline.csv`
- Current CSV: `core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `53`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2583`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000015 | 0.000019 | 0.7895 | 26.67% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.040098 | 0.048023 | 0.8350 | 19.76% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.001542 | 0.001821 | 0.8468 | 18.09% |
| suite=core_mat, op=GEMM, variant=fp32_nn_kernel_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precomputed_workspace | 0.063542 | 0.073929 | 0.8595 | 16.35% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.245912 | 0.282658 | 0.8700 | 14.94% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.073073 | 0.083937 | 0.8706 | 14.87% |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | 0.031423 | 0.035800 | 0.8777 | 13.93% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.027921 | 0.031777 | 0.8787 | 13.81% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=GEMM, variant=fp32_nt_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=recreate | 0.036383 | 0.041071 | 0.8859 | 12.89% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.027302 | 0.030785 | 0.8869 | 12.76% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000102 | 0.000115 | 0.8870 | 12.75% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.019362 | 0.021806 | 0.8879 | 12.62% |
| suite=core_mat, op=GEMM, variant=fp32_nt_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.033896 | 0.038146 | 0.8886 | 12.54% |
| suite=core_mat, op=RANDN, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 1.131304 | 1.272583 | 0.8890 | 12.49% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=recreate | 0.032856 | 0.036862 | 0.8913 | 12.19% |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | 0.032121 | 0.035915 | 0.8944 | 11.81% |
