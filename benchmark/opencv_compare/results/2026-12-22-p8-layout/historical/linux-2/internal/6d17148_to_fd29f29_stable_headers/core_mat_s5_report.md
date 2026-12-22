# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/6d17148_to_fd29f29_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_fd29f29_stable_headers/core_mat_s5_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `19 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `19 / 716`
- Geomean speedup: `1.0103`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | scalar | avx2 |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | opencv_ui | avx2 |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | scalar | avx2 |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | opencv_ui | avx2 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.056661 | 0.066332 | 0.8542 | 17.07% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000102 | 0.000117 | 0.8718 | 14.71% |
| suite=core_mat, op=NORM, variant=inf_single_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.016920 | 0.019292 | 0.8770 | 14.02% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000201 | 0.000229 | 0.8777 | 13.93% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.218214 | 0.247387 | 0.8821 | 13.37% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=1920x1080C1, allocation_mode=reuse | 0.000017 | 0.000019 | 0.8947 | 11.76% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.072899 | 0.081411 | 0.8954 | 11.68% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.218235 | 0.243118 | 0.8977 | 11.40% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.016900 | 0.018774 | 0.9002 | 11.09% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.219774 | 0.243119 | 0.9040 | 10.62% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=640x480C1, allocation_mode=reuse | 0.061106 | 0.067581 | 0.9042 | 10.60% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000249 | 0.000275 | 0.9055 | 10.44% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.219608 | 0.241954 | 0.9076 | 10.18% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.062939 | 0.069224 | 0.9092 | 9.99% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000587 | 0.000641 | 0.9158 | 9.20% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_wide_m256_k32_n256, depth=CV_32F, channels=1, layout=continuous, shape=256x256C1, allocation_mode=precompute | 0.001324 | 0.001445 | 0.9163 | 9.14% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.151156 | 0.164348 | 0.9197 | 8.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000578 | 0.000628 | 0.9204 | 8.65% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009227 | 0.009995 | 0.9232 | 8.32% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.074417 | 0.080350 | 0.9262 | 7.97% |
