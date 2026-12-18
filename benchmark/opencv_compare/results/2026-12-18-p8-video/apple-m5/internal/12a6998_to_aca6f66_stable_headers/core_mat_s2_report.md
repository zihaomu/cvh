# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-video-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s2_baseline.csv`
- Current CSV: `build-p8-video-evidence/internal/12a6998_to_aca6f66_stable_headers/core_mat_s2_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `aca6f6624a9b8d27f58e367f6657359702945b96`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `63 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `63 / 716`
- Geomean speedup: `0.9951`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.017471 | 0.071308 | 0.2450 | 308.15% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.039846 | 0.118531 | 0.3362 | 197.47% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.016598 | 0.039775 | 0.4173 | 139.64% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040090 | 0.094748 | 0.4231 | 136.34% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012506 | 0.027758 | 0.4505 | 121.96% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_8U, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.031517 | 0.053996 | 0.5837 | 71.32% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044088 | 0.075054 | 0.5874 | 70.24% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007008 | 0.008871 | 0.7900 | 26.58% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.068867 | 0.086010 | 0.8007 | 24.89% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000110 | 0.000135 | 0.8148 | 22.73% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.068956 | 0.082208 | 0.8388 | 19.22% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=reuse | 0.000021 | 0.000025 | 0.8400 | 19.05% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.467685 | 0.552963 | 0.8458 | 18.23% |
| suite=core_mat, op=SUM, variant=all_channels_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000056 | 0.000065 | 0.8615 | 16.07% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000135 | 0.000156 | 0.8654 | 15.56% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.043031 | 0.049508 | 0.8692 | 15.05% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000131 | 0.000150 | 0.8733 | 14.50% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.006465 | 0.007369 | 0.8773 | 13.98% |
