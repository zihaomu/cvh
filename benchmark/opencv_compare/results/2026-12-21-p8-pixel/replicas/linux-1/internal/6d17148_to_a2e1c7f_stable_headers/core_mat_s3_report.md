# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/core_mat_s3_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `71 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `71 / 716`
- Geomean speedup: `0.9939`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000034 | 0.000066 | 0.5152 | 94.12% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.007970 | 0.014560 | 0.5474 | 82.69% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.330238 | 0.539158 | 0.6125 | 63.26% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.213368 | 0.329118 | 0.6483 | 54.25% |
| suite=core_mat, op=COPY_TO, variant=partial_mask, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.068720 | 0.099916 | 0.6878 | 45.40% |
| suite=core_mat, op=EXTRACT_CHANNEL, variant=last_channel, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.025524 | 0.036660 | 0.6962 | 43.63% |
| suite=core_mat, op=INSERT_CHANNEL, variant=channel_0_to_last, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.038514 | 0.050784 | 0.7584 | 31.86% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.399035 | 0.515820 | 0.7736 | 29.27% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_skinny_m32_k512_n64, depth=CV_32F, channels=1, layout=continuous, shape=64x32C1, allocation_mode=precompute | 0.004778 | 0.006151 | 0.7768 | 28.74% |
| suite=core_mat, op=MIN, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.847789 | 1.084896 | 0.7814 | 27.97% |
| suite=core_mat, op=GEMM, variant=fp32_pack_b_only_square_128, depth=CV_32F, channels=1, layout=continuous, shape=128x128C1, allocation_mode=precompute | 0.002364 | 0.002993 | 0.7898 | 26.61% |
| suite=core_mat, op=MAT_CONVERTTO, variant=CV_8U, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 2.015282 | 2.395326 | 0.8413 | 18.86% |
| suite=core_mat, op=MEAN, variant=all_channels_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 1.139129 | 1.347163 | 0.8456 | 18.26% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.035945 | 0.042411 | 0.8475 | 17.99% |
| suite=core_mat, op=NORM, variant=inf_diff_zero_threads_1, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=none | 0.020371 | 0.023967 | 0.8500 | 17.65% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.057638 | 0.067298 | 0.8565 | 16.76% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=3, layout=none, shape=1920x1080C3, allocation_mode=reuse | 0.000012 | 0.000014 | 0.8571 | 16.67% |
| suite=core_mat, op=NORM, variant=l1_single_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.053894 | 0.062739 | 0.8590 | 16.41% |
| suite=core_mat, op=MIN_MAX_IDX, variant=first_tie_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.089977 | 0.104195 | 0.8635 | 15.80% |
| suite=core_mat, op=MIN_MAX_LOC, variant=first_tie_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.089680 | 0.103634 | 0.8654 | 15.56% |
