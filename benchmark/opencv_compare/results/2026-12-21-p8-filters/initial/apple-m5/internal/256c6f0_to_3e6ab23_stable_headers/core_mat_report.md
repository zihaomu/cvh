# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-filters-evidence/internal/256c6f0_to_3e6ab23_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-p8-filters-evidence/internal/256c6f0_to_3e6ab23_stable_headers/core_mat_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `78 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `78 / 716`
- Geomean speedup: `1.0299`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000042 | 0.000090 | 0.4667 | 114.29% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.110769 | 0.224477 | 0.4935 | 102.65% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.300367 | 0.576085 | 0.5214 | 91.79% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.007137 | 0.009108 | 0.7836 | 27.62% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.042163 | 0.052317 | 0.8059 | 24.08% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.308867 | 0.377531 | 0.8181 | 22.23% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000235 | 0.000285 | 0.8246 | 21.28% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.286671 | 0.346669 | 0.8269 | 20.93% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010960 | 0.013206 | 0.8299 | 20.49% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000148 | 0.000177 | 0.8362 | 19.59% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=recreate | 0.000240 | 0.000287 | 0.8362 | 19.58% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.137667 | 0.164350 | 0.8376 | 19.38% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.018483 | 0.021869 | 0.8452 | 18.32% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.234779 | 0.276665 | 0.8486 | 17.84% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.059750 | 0.070312 | 0.8498 | 17.68% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.081360 | 0.095496 | 0.8520 | 17.37% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.299240 | 0.349804 | 0.8555 | 16.90% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.222660 | 0.259912 | 0.8567 | 16.73% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043090 | 0.050279 | 0.8570 | 16.68% |
