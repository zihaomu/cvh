# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-core-mat-neon-tests/diagnostics/p8-gate/apple-m5/aa/core_mat_s2_baseline.csv`
- Current CSV: `build-core-mat-neon-tests/diagnostics/p8-gate/apple-m5/aa/core_mat_s2_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `5aded649ee81374e32b51fc4bbdd376daa860009`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `71 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `70 / 716`
- Geomean speedup: `1.0033`

## Boundary Differences

| Case | Baseline ms | Current ms | Legacy failed | Exact failed |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000125 | 0.000135 | True | False |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.272165 | 0.416533 | 0.6534 | 53.04% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.574583 | 0.778915 | 0.7377 | 35.56% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008127 | 0.010442 | 0.7783 | 28.49% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000125 | 0.000160 | 0.7812 | 28.00% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000067 | 0.000085 | 0.7882 | 26.87% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.290735 | 0.365535 | 0.7954 | 25.73% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.241154 | 0.302942 | 0.7960 | 25.62% |
| suite=core_mat, op=RANDU, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 0.409750 | 0.514173 | 0.7969 | 25.48% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016598 | 0.020381 | 0.8144 | 22.79% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=recreate | 0.016538 | 0.019915 | 0.8304 | 20.42% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.018346 | 1.205206 | 0.8450 | 18.35% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000150 | 0.000177 | 0.8475 | 18.00% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.019329 | 0.022679 | 0.8523 | 17.33% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 2.085394 | 2.427596 | 0.8590 | 16.41% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000025 | 0.000029 | 0.8621 | 16.00% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000152 | 0.000175 | 0.8686 | 15.13% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.015471 | 0.017804 | 0.8690 | 15.08% |
| suite=core_mat, op=RANDN, variant=C3, depth=CV_8U, channels=3, layout=continuous, shape=320x240, allocation_mode=reuse | 1.354062 | 1.556331 | 0.8700 | 14.94% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.782038 | 0.898067 | 0.8708 | 14.84% |
| suite=core_mat, op=REDUCE_ARG_MAX, variant=axis_0_last, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.079765 | 0.091200 | 0.8746 | 14.34% |
