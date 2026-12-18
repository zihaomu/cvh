# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-five-evidence/internal/075df85_to_8b100a2_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-p8-five-evidence/internal/075df85_to_8b100a2_stable_headers/core_mat_s5_current.csv`
- Revisions: `075df852931891e8fc9076c939c1e2665dd12a2e` → `8b100a290d6f50a32e35d359cf3a8464d433e813`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `97 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `97 / 716`
- Geomean speedup: `0.9844`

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
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.453377 | 2.202794 | 0.2058 | 385.86% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000958 | 0.003383 | 0.2832 | 253.13% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010815 | 0.036102 | 0.2996 | 233.81% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.003823 | 0.011158 | 0.3426 | 191.87% |
| suite=core_mat, op=NORMALIZE, variant=l2_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.471519 | 1.293417 | 0.3646 | 174.31% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000042 | 0.000096 | 0.4375 | 128.57% |
| suite=core_mat, op=NORMALIZE_APPLY_SCALE, variant=f32_to_f32_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.036485 | 0.071083 | 0.5133 | 94.83% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.357833 | 0.652858 | 0.5481 | 82.45% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.586217 | 1.050571 | 0.5580 | 79.21% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.004042 | 0.007056 | 0.5728 | 74.57% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.048767 | 0.084531 | 0.5769 | 73.34% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.048544 | 0.070567 | 0.6879 | 45.37% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.040608 | 0.058910 | 0.6893 | 45.07% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.149833 | 0.215171 | 0.6963 | 43.61% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.410931 | 0.578269 | 0.7106 | 40.72% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.317819 | 0.441979 | 0.7191 | 39.07% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.357877 | 0.477056 | 0.7502 | 33.30% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.198146 | 0.263631 | 0.7516 | 33.05% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000013 | 0.000017 | 0.7647 | 30.77% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.006796 | 0.008873 | 0.7659 | 30.56% |
