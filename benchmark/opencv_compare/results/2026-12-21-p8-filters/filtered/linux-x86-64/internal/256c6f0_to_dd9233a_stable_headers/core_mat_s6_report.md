# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s6_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `14 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `14 / 716`
- Geomean speedup: `1.0011`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000014 | 0.000022 | 0.6364 | 57.14% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000018 | 0.000027 | 0.6667 | 50.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000024 | 0.000036 | 0.6667 | 50.00% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000076 | 0.000103 | 0.7379 | 35.53% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000025 | 0.000033 | 0.7576 | 32.00% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000048 | 0.000057 | 0.8421 | 18.75% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.025443 | 0.029472 | 0.8633 | 15.84% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.011127 | 0.012575 | 0.8849 | 13.01% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.004123 | 0.004600 | 0.8963 | 11.57% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000291 | 0.000323 | 0.9009 | 11.00% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.013441 | 0.014650 | 0.9175 | 8.99% |
| suite=core_mat, op=POW, variant=power_1_75_f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.501822 | 0.544838 | 0.9210 | 8.57% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=640x480C3, allocation_mode=reuse | 0.025887 | 0.028092 | 0.9215 | 8.52% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000443 | 0.000480 | 0.9229 | 8.35% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000050 | 0.000054 | 0.9259 | 8.00% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.065093 | 0.070187 | 0.9274 | 7.83% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.065330 | 0.070371 | 0.9284 | 7.72% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.064976 | 0.069868 | 0.9300 | 7.53% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.065203 | 0.070005 | 0.9314 | 7.36% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.008440 | 0.009059 | 0.9317 | 7.33% |
