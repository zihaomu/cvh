# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-core-mat-neon-tests/diagnostics/p8-gate/apple-m5/aa/core_mat_s3_baseline.csv`
- Current CSV: `build-core-mat-neon-tests/diagnostics/p8-gate/apple-m5/aa/core_mat_s3_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `5aded649ee81374e32b51fc4bbdd376daa860009`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `356 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `356 / 716`
- Geomean speedup: `0.9500`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=recreate | 0.004083 | 0.007312 | 0.5584 | 79.08% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.831387 | 1.454994 | 0.5714 | 75.01% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.264479 | 0.417669 | 0.6332 | 57.92% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.262915 | 0.414637 | 0.6341 | 57.71% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.695100 | 1.075171 | 0.6465 | 54.68% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.158881 | 0.240683 | 0.6601 | 51.49% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.315131 | 0.476475 | 0.6614 | 51.20% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.391375 | 0.591390 | 0.6618 | 51.11% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.300356 | 0.453850 | 0.6618 | 51.10% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.989123 | 2.907698 | 0.6841 | 46.18% |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.269292 | 0.383223 | 0.7027 | 42.31% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.399952 | 0.547098 | 0.7310 | 36.79% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.066742 | 0.090344 | 0.7388 | 35.36% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.453646 | 0.610748 | 0.7428 | 34.63% |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.035635 | 0.046835 | 0.7609 | 31.43% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.873275 | 1.125733 | 0.7757 | 28.91% |
| suite=core_mat, op=BROADCAST, variant=prepend_extent_2, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.373067 | 0.479327 | 0.7783 | 28.48% |
| suite=core_mat, op=ABSDIFF, variant=mat_scalar, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.033763 | 0.043083 | 0.7837 | 27.60% |
| suite=core_mat, op=REPEAT, variant=2x2, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.022415 | 0.028465 | 0.7875 | 26.99% |
