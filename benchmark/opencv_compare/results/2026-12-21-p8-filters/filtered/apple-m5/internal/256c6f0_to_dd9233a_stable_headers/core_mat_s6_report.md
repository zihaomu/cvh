# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-filter-fix-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-p8-filter-fix-evidence/internal/256c6f0_to_dd9233a_stable_headers/core_mat_s6_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `128 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `128 / 716`
- Geomean speedup: `0.9771`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.114771 | 0.184125 | 0.6233 | 60.43% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.227410 | 0.364494 | 0.6239 | 60.28% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.224660 | 0.353640 | 0.6353 | 57.41% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.205410 | 0.320467 | 0.6410 | 56.01% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.204423 | 0.317700 | 0.6434 | 55.41% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.079177 | 1.660985 | 0.6497 | 53.91% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.213442 | 0.328206 | 0.6503 | 53.77% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.882260 | 1.284477 | 0.6869 | 45.59% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.198723 | 0.286029 | 0.6948 | 43.93% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.251198 | 0.348273 | 0.7213 | 38.64% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.208787 | 0.285440 | 0.7315 | 36.71% |
| suite=core_mat, op=MEAN_STDDEV, variant=all_channels_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.433944 | 0.589992 | 0.7355 | 35.96% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000112 | 0.000148 | 0.7568 | 32.14% |
| suite=core_mat, op=NORM, variant=l2_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.122631 | 0.155425 | 0.7890 | 26.74% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000035 | 0.000044 | 0.7955 | 25.71% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000106 | 0.000133 | 0.7970 | 25.47% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000040 | 0.000050 | 0.8000 | 25.00% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_32F, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000017 | 0.000021 | 0.8095 | 23.53% |
