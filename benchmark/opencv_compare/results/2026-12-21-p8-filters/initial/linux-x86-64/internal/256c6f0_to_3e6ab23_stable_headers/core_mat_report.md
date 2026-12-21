# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/256c6f0_to_3e6ab23_stable_headers/core_mat_baseline.csv`
- Current CSV: `build-evidence/internal/256c6f0_to_3e6ab23_stable_headers/core_mat_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `9 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `9 / 716`
- Geomean speedup: `1.0010`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040410 | 0.049595 | 0.8148 | 22.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.040456 | 0.049509 | 0.8171 | 22.38% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042068 | 0.050463 | 0.8336 | 19.96% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.824683 | 0.932078 | 0.8848 | 13.02% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.310187 | 0.345301 | 0.8983 | 11.32% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.112685 | 0.124923 | 0.9020 | 10.86% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.182324 | 0.199483 | 0.9140 | 9.41% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.076672 | 0.083512 | 0.9181 | 8.92% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000361 | 0.000393 | 0.9186 | 8.86% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.478999 | 0.513058 | 0.9336 | 7.11% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.022550 | 0.023697 | 0.9516 | 5.09% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000041 | 0.000043 | 0.9535 | 4.88% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.312648 | 0.327851 | 0.9536 | 4.86% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.038709 | 0.040370 | 0.9589 | 4.29% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000306 | 0.000318 | 0.9623 | 3.92% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.012891 | 0.013392 | 0.9626 | 3.89% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.208052 | 0.215960 | 0.9634 | 3.80% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.307691 | 0.319224 | 0.9639 | 3.75% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.230104 | 1.275842 | 0.9642 | 3.72% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.012425 | 0.012882 | 0.9645 | 3.68% |
