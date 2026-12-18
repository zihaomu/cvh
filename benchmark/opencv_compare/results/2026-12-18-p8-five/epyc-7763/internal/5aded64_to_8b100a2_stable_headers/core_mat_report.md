# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_8b100a2_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_8b100a2_stable_headers/core_mat_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `8b100a290d6f50a32e35d359cf3a8464d433e813`
- Data: `valid`
- Checksum changes requiring review: `2`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `19 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `19 / 716`
- Geomean speedup: `1.5238`

## Checksum Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 2381061353996823543 | 7332539910325353395 |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=packed_b | 2381061353996823543 | 7332539910325353395 |

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.050125 | 0.076293 | 0.6570 | 52.21% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.048435 | 0.058696 | 0.8252 | 21.19% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.007781 | 0.009074 | 0.8575 | 16.62% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=recreate | 0.028041 | 0.032534 | 0.8619 | 16.02% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.020628 | 0.023670 | 0.8715 | 14.75% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.097312 | 0.109884 | 0.8856 | 12.92% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010364 | 0.011499 | 0.9013 | 10.95% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000064 | 0.000071 | 0.9014 | 10.94% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.009585 | 0.010572 | 0.9066 | 10.30% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.056184 | 0.061677 | 0.9109 | 9.78% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000064 | 0.000070 | 0.9143 | 9.38% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000064 | 0.000070 | 0.9143 | 9.38% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.084494 | 0.092321 | 0.9152 | 9.26% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000054 | 0.000059 | 0.9153 | 9.26% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.018875 | 0.020619 | 0.9154 | 9.24% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000065 | 0.000071 | 0.9155 | 9.23% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.050838 | 0.055412 | 0.9175 | 9.00% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.056574 | 0.061536 | 0.9194 | 8.77% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.020223 | 0.021904 | 0.9233 | 8.31% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.051021 | 0.055059 | 0.9267 | 7.91% |
