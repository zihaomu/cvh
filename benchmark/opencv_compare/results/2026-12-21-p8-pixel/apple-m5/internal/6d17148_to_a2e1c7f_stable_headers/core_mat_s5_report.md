# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-pixel-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-p8-pixel-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s5_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `291 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `291 / 716`
- Geomean speedup: `0.9307`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.114288 | 0.477383 | 0.2394 | 317.70% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.159735 | 0.413285 | 0.3865 | 158.73% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.019008 | 0.031360 | 0.6061 | 64.98% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.254229 | 0.396496 | 0.6412 | 55.96% |
| suite=core_mat, op=REDUCE_ARG_MAX, variant=axis_0_last, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.013556 | 1.575283 | 0.6434 | 55.42% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.271606 | 0.420921 | 0.6453 | 54.97% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 10.316596 | 15.466152 | 0.6670 | 49.92% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.063708 | 0.094671 | 0.6729 | 48.60% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.076440 | 0.113250 | 0.6750 | 48.16% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.278033 | 0.410129 | 0.6779 | 47.51% |
| suite=core_mat, op=EXTRACT_CHANNEL, variant=last_channel, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.117394 | 0.171817 | 0.6833 | 46.36% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000013 | 0.000019 | 0.6842 | 46.15% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.198604 | 0.290102 | 0.6846 | 46.07% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.877563 | 2.717029 | 0.6910 | 44.71% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.105300 | 0.151254 | 0.6962 | 43.64% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.261804 | 0.375085 | 0.6980 | 43.27% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.068517 | 0.097269 | 0.7044 | 41.96% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.199396 | 0.277963 | 0.7173 | 39.40% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.070240 | 0.097681 | 0.7191 | 39.07% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.313571 | 0.435577 | 0.7199 | 38.91% |
