# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_s4_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `45 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `45 / 716`
- Geomean speedup: `1.0543`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=packed_b | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=packed_b | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=recreate | neon | sme |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=packed_b | neon | sme |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.128348 | 0.177985 | 0.7211 | 38.67% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.218133 | 0.273256 | 0.7983 | 25.27% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.192415 | 0.236783 | 0.8126 | 23.06% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000121 | 0.000144 | 0.8403 | 19.01% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=recreate | 0.078977 | 0.092804 | 0.8510 | 17.51% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.025606 | 0.029615 | 0.8646 | 15.66% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=1920x1080C3, allocation_mode=reuse | 0.080246 | 0.092548 | 0.8671 | 15.33% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.191340 | 0.219092 | 0.8733 | 14.50% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.075717 | 0.085931 | 0.8811 | 13.49% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000015 | 0.000017 | 0.8824 | 13.33% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.001531 | 0.001731 | 0.8845 | 13.06% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.043742 | 0.049337 | 0.8866 | 12.79% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011206 | 0.012612 | 0.8885 | 12.55% |
| suite=core_mat, op=GEMM, variant=fp32_nt_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 0.026427 | 0.029681 | 0.8904 | 12.31% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.079583 | 0.088929 | 0.8949 | 11.74% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precompute | 0.005038 | 0.005627 | 0.8953 | 11.69% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000131 | 0.000146 | 0.8973 | 11.45% |
