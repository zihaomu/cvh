# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/075df85_to_8b100a2_stable_headers/core_mat_s4_baseline.csv`
- Current CSV: `build-evidence/internal/075df85_to_8b100a2_stable_headers/core_mat_s4_current.csv`
- Revisions: `075df852931891e8fc9076c939c1e2665dd12a2e` → `8b100a290d6f50a32e35d359cf3a8464d433e813`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `48 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `48 / 716`
- Geomean speedup: `1.0139`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | opencv_ui |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.469262 | 0.652733 | 0.7189 | 39.10% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000463 | 0.000569 | 0.8137 | 22.89% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010898 | 0.013375 | 0.8148 | 22.73% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.048511 | 0.059060 | 0.8214 | 21.75% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000463 | 0.000557 | 0.8312 | 20.30% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.024688 | 0.029667 | 0.8322 | 20.17% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.045318 | 0.054134 | 0.8371 | 19.45% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.045257 | 0.053661 | 0.8434 | 18.57% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043485 | 0.050832 | 0.8555 | 16.90% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.022428 | 0.026087 | 0.8597 | 16.31% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000455 | 0.000528 | 0.8617 | 16.04% |
| suite=core_mat, op=REDUCE_ARG_MAX, variant=axis_0_last, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000727 | 0.000840 | 0.8655 | 15.54% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.045082 | 0.052004 | 0.8669 | 15.35% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.041338 | 0.047577 | 0.8689 | 15.09% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000075 | 0.000086 | 0.8721 | 14.67% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000463 | 0.000530 | 0.8736 | 14.47% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.046758 | 0.053155 | 0.8797 | 13.68% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044087 | 0.049961 | 0.8824 | 13.32% |
| suite=core_mat, op=NORM, variant=l1_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.052830 | 0.059840 | 0.8829 | 13.27% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038976 | 0.044146 | 0.8829 | 13.26% |
