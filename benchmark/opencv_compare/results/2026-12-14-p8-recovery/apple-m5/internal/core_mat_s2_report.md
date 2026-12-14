# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-recovery-evidence/internal/5aded64_to_554e825_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-p8-recovery-evidence/internal/5aded64_to_554e825_stable_headers/core_mat_s2_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `82`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0989`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 0.334281 | 0.658381 | 0.5077 | 96.95% |
| suite=core_mat, op=NORM, variant=l2_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000083 | 0.000131 | 0.6336 | 57.83% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000083 | 0.000131 | 0.6336 | 57.83% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000069 | 0.000102 | 0.6765 | 47.83% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000069 | 0.000100 | 0.6900 | 44.93% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000031 | 0.000044 | 0.7045 | 41.94% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000031 | 0.000042 | 0.7381 | 35.48% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000073 | 0.000090 | 0.8111 | 23.29% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.393081 | 0.478479 | 0.8215 | 21.73% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000060 | 0.000073 | 0.8219 | 21.67% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000019 | 0.000023 | 0.8261 | 21.05% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000044 | 0.000052 | 0.8462 | 18.18% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.857106 | 1.000908 | 0.8563 | 16.78% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000333 | 0.000387 | 0.8605 | 16.22% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.001481 | 0.001715 | 0.8636 | 15.80% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.392756 | 0.453610 | 0.8658 | 15.49% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.101477 | 0.116994 | 0.8674 | 15.29% |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_32F, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 0.324354 | 0.373696 | 0.8680 | 15.21% |
| suite=core_mat, op=RANDN, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 1.108446 | 1.274223 | 0.8699 | 14.96% |
