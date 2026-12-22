# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/6d17148_to_fd29f29_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_fd29f29_stable_headers/core_mat_s3_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `20 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `20 / 716`
- Geomean speedup: `1.0092`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | avx2 |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | opencv_ui | avx2 |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | avx2 |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | opencv_ui | avx2 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.003951 | 0.006483 | 0.6094 | 64.09% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.039589 | 0.050459 | 0.7846 | 27.46% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009769 | 0.012233 | 0.7986 | 25.22% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005384 | 0.006485 | 0.8302 | 20.45% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012952 | 0.015138 | 0.8556 | 16.88% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.021082 | 0.023979 | 0.8792 | 13.74% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000250 | 0.000283 | 0.8834 | 13.20% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.088225 | 0.099234 | 0.8891 | 12.48% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000200 | 0.000224 | 0.8929 | 12.00% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000280 | 0.000313 | 0.8946 | 11.79% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000017 | 0.000019 | 0.8947 | 11.76% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.044355 | 0.049302 | 0.8997 | 11.15% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.064736 | 0.071589 | 0.9043 | 10.59% |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000855 | 0.000945 | 0.9048 | 10.53% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.134792 | 1.249495 | 0.9082 | 10.11% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000065 | 0.000071 | 0.9155 | 9.23% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.026884 | 0.029288 | 0.9179 | 8.94% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000126 | 0.000137 | 0.9197 | 8.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010835 | 0.011764 | 0.9210 | 8.57% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000589 | 0.000639 | 0.9218 | 8.49% |
