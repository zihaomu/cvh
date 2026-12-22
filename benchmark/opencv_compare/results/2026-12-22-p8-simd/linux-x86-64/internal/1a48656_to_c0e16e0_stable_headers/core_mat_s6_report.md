# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-evidence/internal/1a48656_to_c0e16e0_stable_headers/core_mat_s6_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `26 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `26 / 716`
- Geomean speedup: `0.9950`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.175368 | 0.232902 | 0.7530 | 32.81% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.175549 | 0.232632 | 0.7546 | 32.52% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.176080 | 0.232723 | 0.7566 | 32.17% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.176606 | 0.233003 | 0.7580 | 31.93% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.122189 | 0.158144 | 0.7726 | 29.43% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.138430 | 0.175066 | 0.7907 | 26.47% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.138613 | 0.173656 | 0.7982 | 25.28% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032681 | 0.039183 | 0.8341 | 19.90% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032873 | 0.039153 | 0.8396 | 19.10% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032832 | 0.039044 | 0.8409 | 18.92% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 2.104459 | 2.502417 | 0.8410 | 18.91% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.032718 | 0.038781 | 0.8437 | 18.53% |
| suite=core_mat, op=MAT_SETTO, variant=scalar_all, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.063697 | 0.075099 | 0.8482 | 17.90% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.003174 | 0.003739 | 0.8489 | 17.80% |
| suite=core_mat, op=FIND_NON_ZERO, variant=random_dense, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.248004 | 0.291345 | 0.8512 | 17.48% |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.402278 | 0.459627 | 0.8752 | 14.26% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.215095 | 0.244041 | 0.8814 | 13.46% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.035635 | 0.039939 | 0.8922 | 12.08% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.138573 | 0.154149 | 0.8990 | 11.24% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.004424 | 0.004908 | 0.9014 | 10.94% |
