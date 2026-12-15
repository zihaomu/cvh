# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_baseline.csv`
- Current CSV: `core_mat_current.csv`
- Compared cases: `21`
- Missing cases: `0`
- Added cases: `0`
- Failures: `5`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0313`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000106 | 0.000121 | 0.8760 | 14.15% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000009 | 0.000010 | 0.9000 | 11.11% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000009 | 0.000010 | 0.9000 | 11.11% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000086 | 0.000095 | 0.9053 | 10.47% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000010 | 0.000011 | 0.9091 | 10.00% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000039 | 0.000040 | 0.9750 | 2.56% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000041 | 0.000042 | 0.9762 | 2.44% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000009 | 0.000009 | 1.0000 | 0.00% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000099 | 0.000099 | 1.0000 | 0.00% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=reuse | 0.000009 | 0.000009 | 1.0000 | 0.00% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000109 | 0.000109 | 1.0000 | 0.00% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000010 | 0.000010 | 1.0000 | 0.00% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000108 | 0.000107 | 1.0093 | -0.93% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000104 | 0.000102 | 1.0196 | -1.92% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000136 | 0.000126 | 1.0794 | -7.35% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000122 | 0.000105 | 1.1619 | -13.93% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000114 | 0.000098 | 1.1633 | -14.04% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=640x480C3, allocation_mode=recreate | 0.000117 | 0.000100 | 1.1700 | -14.53% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000124 | 0.000105 | 1.1810 | -15.32% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000021 | 0.000017 | 1.2353 | -19.05% |
