# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/5aded64_to_7040e28_stable_headers/core_mat_s6_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_7040e28_stable_headers/core_mat_s6_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `7040e282de9bc79eeb7238676467f12172df0dcd`
- Data: `valid`
- Checksum changes requiring review: `2`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `30 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `30 / 716`
- Geomean speedup: `1.3811`

## Checksum Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=GEMM, variant=fp32_nn_end_to_end_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=recreate | 2381061353996823543 | 7332539910325353395 |
| suite=core_mat, op=GEMM, variant=fp32_nn_pack_once_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=packed_b | 2381061353996823543 | 7332539910325353395 |

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | scalar | opencv_ui |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | scalar | opencv_ui |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000379 | 0.000579 | 0.6546 | 52.77% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.056910 | 0.079906 | 0.7122 | 40.41% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.057039 | 0.077397 | 0.7370 | 35.69% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.059168 | 0.079404 | 0.7452 | 34.20% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.058696 | 0.078682 | 0.7460 | 34.05% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.689800 | 0.919888 | 0.7499 | 33.36% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.691294 | 0.915824 | 0.7548 | 32.48% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.692526 | 0.913987 | 0.7577 | 31.98% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.691316 | 0.912155 | 0.7579 | 31.94% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.690509 | 0.910873 | 0.7581 | 31.91% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.690932 | 0.910886 | 0.7585 | 31.83% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.059857 | 0.078661 | 0.7609 | 31.41% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.059185 | 0.077575 | 0.7629 | 31.07% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.009582 | 0.012463 | 0.7688 | 30.07% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000166 | 0.000214 | 0.7757 | 28.92% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000207 | 0.000245 | 0.8449 | 18.36% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 4.159420 | 4.841870 | 0.8591 | 16.41% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.619645 | 0.717349 | 0.8638 | 15.77% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.928509 | 1.065501 | 0.8714 | 14.75% |
| suite=core_mat, op=VCONCAT, variant=two_equal_inputs, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000099 | 0.000113 | 0.8761 | 14.14% |
