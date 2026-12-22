# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-p8-layout-evidence/internal/e2cea97_to_fd29f29_stable_headers/core_mat_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `104 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `104 / 716`
- Geomean speedup: `1.0114`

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
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000094 | 0.000215 | 0.4372 | 128.72% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000273 | 0.000527 | 0.5180 | 93.04% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001312 | 0.002531 | 0.5184 | 92.91% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000096 | 0.000185 | 0.5189 | 92.71% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000273 | 0.000523 | 0.5220 | 91.58% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000119 | 0.000227 | 0.5242 | 90.76% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000202 | 0.000383 | 0.5274 | 89.60% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000123 | 0.000233 | 0.5279 | 89.43% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000015 | 0.000021 | 0.7143 | 40.00% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000152 | 0.000204 | 0.7451 | 34.21% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.091419 | 0.120646 | 0.7577 | 31.97% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.026810 | 0.035119 | 0.7634 | 30.99% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.032794 | 0.042440 | 0.7727 | 29.41% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.075500 | 0.096975 | 0.7786 | 28.44% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.037204 | 0.047542 | 0.7826 | 27.79% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.280842 | 0.357944 | 0.7846 | 27.45% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.301727 | 0.382146 | 0.7896 | 26.65% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.126100 | 0.159642 | 0.7899 | 26.60% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.000046 | 0.000058 | 0.7931 | 26.09% |
