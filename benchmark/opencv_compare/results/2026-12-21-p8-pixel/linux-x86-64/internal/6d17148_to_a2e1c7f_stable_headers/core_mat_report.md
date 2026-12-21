# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `50 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `49 / 716`
- Geomean speedup: `0.9831`

## Boundary Differences

| Case | Baseline ms | Current ms | Legacy failed | Exact failed |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000125 | 0.000135 | True | False |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008208 | 0.026083 | 0.3147 | 217.78% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010897 | 0.026173 | 0.4163 | 140.19% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.035922 | 0.073625 | 0.4879 | 104.96% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.036112 | 0.073122 | 0.4939 | 102.49% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.139095 | 0.261640 | 0.5316 | 88.10% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 2.469998 | 3.688019 | 0.6697 | 49.31% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000036 | 0.000053 | 0.6792 | 47.22% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.783581 | 1.098958 | 0.7130 | 40.25% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.738040 | 1.026151 | 0.7192 | 39.04% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000037 | 0.000051 | 0.7255 | 37.84% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.324017 | 0.438108 | 0.7396 | 35.21% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.153710 | 0.206352 | 0.7449 | 34.25% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000063 | 0.000083 | 0.7590 | 31.75% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.136265 | 0.177205 | 0.7690 | 30.04% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.024172 | 0.029450 | 0.8208 | 21.84% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.002570 | 0.003124 | 0.8227 | 21.56% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.024361 | 0.029373 | 0.8294 | 20.57% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.248527 | 0.298924 | 0.8314 | 20.28% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.322160 | 0.386777 | 0.8329 | 20.06% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.253068 | 0.303164 | 0.8348 | 19.80% |
