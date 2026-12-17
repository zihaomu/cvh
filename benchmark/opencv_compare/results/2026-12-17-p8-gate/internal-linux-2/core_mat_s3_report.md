# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/core_mat_s3_current.csv`
- Revisions: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1` → `21e49d76cf6e0156f7ac95f43db1ffc613289d9d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `54 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `54 / 716`
- Geomean speedup: `0.9871`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.010212 | 0.018478 | 0.5527 | 80.94% |
| suite=core_mat, op=CONVERT_FP16, variant=f32_to_fp16, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.021551 | 0.034791 | 0.6194 | 61.44% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.022546 | 0.034185 | 0.6595 | 51.62% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000111 | 0.000167 | 0.6647 | 50.45% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_32F, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.023925 | 0.035652 | 0.6711 | 49.02% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=1, layout=roi, shape=32x32C1, allocation_mode=reuse | 0.000073 | 0.000107 | 0.6822 | 46.58% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.031911 | 0.043186 | 0.7389 | 35.33% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.032266 | 0.042816 | 0.7536 | 32.70% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.032383 | 0.042650 | 0.7593 | 31.70% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.032467 | 0.042651 | 0.7612 | 31.37% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=recreate | 0.031135 | 0.040448 | 0.7698 | 29.91% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_8U, channels=3, layout=roi, shape=640x480C3, allocation_mode=reuse | 0.023957 | 0.031004 | 0.7727 | 29.42% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043405 | 0.055545 | 0.7814 | 27.97% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.036075 | 0.046014 | 0.7840 | 27.55% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044046 | 0.055964 | 0.7870 | 27.06% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043788 | 0.055622 | 0.7872 | 27.03% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.049328 | 0.062439 | 0.7900 | 26.58% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.036186 | 0.045745 | 0.7910 | 26.42% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.044180 | 0.055602 | 0.7946 | 25.85% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.043829 | 0.054743 | 0.8006 | 24.90% |
