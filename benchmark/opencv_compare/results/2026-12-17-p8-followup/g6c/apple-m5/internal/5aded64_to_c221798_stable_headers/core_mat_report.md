# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-followup-evidence/internal/5aded64_to_c221798_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-p8-followup-evidence/internal/5aded64_to_c221798_stable_headers/core_mat_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `c2217983b3d0bb724c6e6e0c0d68adae7287ce6e`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `80 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `80 / 716`
- Geomean speedup: `1.4589`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.004006 | 0.012796 | 0.3131 | 219.42% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.001100 | 0.003496 | 0.3146 | 217.82% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000200 | 0.000483 | 0.4141 | 141.50% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000094 | 0.000223 | 0.4215 | 137.23% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000063 | 0.000148 | 0.4257 | 134.92% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000069 | 0.000162 | 0.4259 | 134.78% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000065 | 0.000152 | 0.4276 | 133.85% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000219 | 0.000508 | 0.4311 | 131.96% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.002804 | 0.006090 | 0.4604 | 117.19% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.003900 | 0.008225 | 0.4742 | 110.90% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000021 | 0.000044 | 0.4773 | 109.52% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000140 | 0.000292 | 0.4795 | 108.57% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.014256 | 0.029481 | 0.4836 | 106.80% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000040 | 0.000081 | 0.4938 | 102.50% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000150 | 0.000302 | 0.4967 | 101.33% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000021 | 0.000042 | 0.5000 | 100.00% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000144 | 0.000287 | 0.5017 | 99.31% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000140 | 0.000279 | 0.5018 | 99.29% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000119 | 0.000235 | 0.5064 | 97.48% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.004333 | 0.008544 | 0.5071 | 97.18% |
