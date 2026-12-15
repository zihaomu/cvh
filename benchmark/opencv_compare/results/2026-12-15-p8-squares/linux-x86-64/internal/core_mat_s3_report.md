# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_898c8e0_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_898c8e0_stable_headers/core_mat_s3_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `79`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.3798`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000085 | 0.000178 | 0.4775 | 109.41% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000051 | 0.000077 | 0.6623 | 50.98% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000120 | 0.000179 | 0.6704 | 49.17% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000123 | 0.000179 | 0.6872 | 45.53% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.190213 | 0.232494 | 0.8181 | 22.23% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.190352 | 0.232448 | 0.8189 | 22.11% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.251929 | 0.300817 | 0.8375 | 19.41% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.251243 | 0.298929 | 0.8405 | 18.98% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.595258 | 0.702962 | 0.8468 | 18.09% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.589859 | 0.694189 | 0.8497 | 17.69% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.593070 | 0.697924 | 0.8498 | 17.68% |
| suite=core_mat, op=NORM, variant=l2_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.215310 | 0.253134 | 0.8506 | 17.57% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.593668 | 0.697489 | 0.8512 | 17.49% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.620957 | 1.904099 | 0.8513 | 17.47% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.385888 | 0.452777 | 0.8523 | 17.33% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.592549 | 0.694423 | 0.8533 | 17.19% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.215659 | 0.252147 | 0.8553 | 16.92% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.276199 | 0.322864 | 0.8555 | 16.90% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.277208 | 0.323683 | 0.8564 | 16.77% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.526248 | 0.614169 | 0.8568 | 16.71% |
