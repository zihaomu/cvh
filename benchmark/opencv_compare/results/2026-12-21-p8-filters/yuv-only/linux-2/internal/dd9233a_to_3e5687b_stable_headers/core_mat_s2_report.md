# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/core_mat_s2_current.csv`
- Revisions: `dd9233a476e5d4eb3b17660e31b12efd84058ebf` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `4 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `4 / 716`
- Geomean speedup: `1.0054`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009099 | 0.013680 | 0.6651 | 50.35% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000538 | 0.000691 | 0.7786 | 28.44% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000081 | 0.000096 | 0.8438 | 18.52% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.006307 | 0.006857 | 0.9198 | 8.72% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000364 | 0.000386 | 0.9430 | 6.04% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000348 | 0.000367 | 0.9482 | 5.46% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005758 | 0.006055 | 0.9509 | 5.16% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.005791 | 0.006089 | 0.9511 | 5.15% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000193 | 0.000202 | 0.9554 | 4.66% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000193 | 0.000202 | 0.9554 | 4.66% |
| suite=core_mat, op=EXP, variant=f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.153705 | 0.160236 | 0.9592 | 4.25% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007088 | 0.007388 | 0.9594 | 4.23% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.114160 | 0.118871 | 0.9604 | 4.13% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.021419 | 0.022271 | 0.9617 | 3.98% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.154380 | 1.200251 | 0.9618 | 3.97% |
| suite=core_mat, op=PATCH_NANS, variant=one_nan_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.083976 | 0.087308 | 0.9618 | 3.97% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000051 | 0.000053 | 0.9623 | 3.92% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012096 | 0.012569 | 0.9624 | 3.91% |
| suite=core_mat, op=NORMALIZE_APPLY_SCALE, variant=f32_to_f32_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.321458 | 0.333558 | 0.9637 | 3.76% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000027 | 0.000028 | 0.9643 | 3.70% |
