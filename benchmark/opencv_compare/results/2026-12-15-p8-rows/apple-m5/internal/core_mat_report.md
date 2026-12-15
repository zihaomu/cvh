# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-allocation-evidence/internal/5aded64_to_57a4df8_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-p8-allocation-evidence/internal/5aded64_to_57a4df8_stable_headers/core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `45`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.4298`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012698 | 0.030321 | 0.4188 | 138.79% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.002106 | 0.003265 | 0.6450 | 55.03% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000198 | 0.000256 | 0.7734 | 29.29% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000154 | 0.000198 | 0.7778 | 28.57% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=recreate | 0.000165 | 0.000210 | 0.7857 | 27.27% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=recreate | 0.000108 | 0.000137 | 0.7883 | 26.85% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.369971 | 0.466348 | 0.7933 | 26.05% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.370767 | 0.466165 | 0.7954 | 25.73% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.001442 | 0.001804 | 0.7993 | 25.10% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000008 | 0.000010 | 0.8000 | 25.00% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.425673 | 0.528175 | 0.8059 | 24.08% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_8U, channels=1, layout=none, shape=32x32C1, allocation_mode=recreate | 0.000129 | 0.000158 | 0.8165 | 22.48% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000046 | 0.000056 | 0.8214 | 21.74% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000110 | 0.000131 | 0.8397 | 19.09% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.041567 | 0.049502 | 0.8397 | 19.09% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.041667 | 0.049508 | 0.8416 | 18.82% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.133802 | 0.158862 | 0.8423 | 18.73% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.337915 | 0.397358 | 0.8504 | 17.59% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.425962 | 0.500558 | 0.8510 | 17.51% |
| suite=core_mat, op=NORMALIZE, variant=l1_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.487740 | 0.572504 | 0.8519 | 17.38% |
