# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-core-mat-neon-tests/diagnostics/p8-gate/apple-m5/bb/core_mat_s3_baseline.csv`
- Current CSV: `build-core-mat-neon-tests/diagnostics/p8-gate/apple-m5/bb/core_mat_s3_current.csv`
- Revisions: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1` → `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `42 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `42 / 716`
- Geomean speedup: `1.0439`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.158777 | 0.288417 | 0.5505 | 81.65% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.000065 | 0.000110 | 0.5909 | 69.23% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.258317 | 0.399435 | 0.6467 | 54.63% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.000094 | 1.308362 | 0.7644 | 30.82% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=reuse | 0.000112 | 0.000140 | 0.8000 | 25.00% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.139506 | 0.174254 | 0.8006 | 24.91% |
| suite=core_mat, op=MAX, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.020315 | 0.025352 | 0.8013 | 24.79% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.475617 | 0.577315 | 0.8238 | 21.38% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.593344 | 1.902733 | 0.8374 | 19.42% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.093456 | 0.111419 | 0.8388 | 19.22% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.092233 | 0.109944 | 0.8389 | 19.20% |
| suite=core_mat, op=SUM, variant=all_channels_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=none | 0.139365 | 0.165473 | 0.8422 | 18.73% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.094063 | 0.111650 | 0.8425 | 18.70% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.096763 | 0.114548 | 0.8447 | 18.38% |
| suite=core_mat, op=REDUCE, variant=axis_0_min_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.365496 | 0.430508 | 0.8490 | 17.79% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.626410 | 1.913685 | 0.8499 | 17.66% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.077429 | 0.090833 | 0.8524 | 17.31% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.096562 | 0.113027 | 0.8543 | 17.05% |
