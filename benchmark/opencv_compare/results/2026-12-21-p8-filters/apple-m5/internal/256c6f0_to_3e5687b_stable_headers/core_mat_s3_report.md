# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-p8-input-paired-evidence/internal/256c6f0_to_3e5687b_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-p8-input-paired-evidence/internal/256c6f0_to_3e5687b_stable_headers/core_mat_s3_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `197 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `197 / 716`
- Geomean speedup: `0.9629`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=HCONCAT, variant=two_equal_inputs, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.205063 | 0.499735 | 0.4103 | 143.70% |
| suite=core_mat, op=REDUCE, variant=axis_1_max_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.039856 | 0.094387 | 0.4223 | 136.82% |
| suite=core_mat, op=REDUCE, variant=axis_1_min_f64_threads_1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.042856 | 0.081210 | 0.5277 | 89.50% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.268958 | 0.487102 | 0.5522 | 81.11% |
| suite=core_mat, op=FIND_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.198231 | 0.297160 | 0.6671 | 49.91% |
| suite=core_mat, op=FIND_NON_ZERO, variant=sparse_tail, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.197629 | 0.279277 | 0.7076 | 41.31% |
| suite=core_mat, op=REDUCE, variant=axis_1_sum_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.385758 | 0.542933 | 0.7105 | 40.74% |
| suite=core_mat, op=HAS_NON_ZERO, variant=all_zero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.079321 | 0.105631 | 0.7509 | 33.17% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.052175 | 0.068492 | 0.7618 | 31.27% |
| suite=core_mat, op=NORM, variant=l1_diff_zero_project_default, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.062179 | 0.081615 | 0.7619 | 31.26% |
| suite=core_mat, op=MAT_CREATE, variant=reuse_same_shape, depth=CV_8U, channels=1, layout=none, shape=640x480C1, allocation_mode=reuse | 0.000013 | 0.000017 | 0.7647 | 30.77% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.273494 | 0.357585 | 0.7648 | 30.75% |
| suite=core_mat, op=MIX_CHANNELS, variant=reverse_channels, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 5.731308 | 7.471662 | 0.7671 | 30.37% |
| suite=core_mat, op=HAS_NON_ZERO, variant=tail_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.083010 | 0.108102 | 0.7679 | 30.23% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=HAS_NON_ZERO, variant=first_nonzero, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000010 | 0.000013 | 0.7692 | 30.00% |
| suite=core_mat, op=EXP, variant=f32, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.189158 | 0.245283 | 0.7712 | 29.67% |
| suite=core_mat, op=COUNT_NON_ZERO, variant=random_dense, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.100867 | 0.130156 | 0.7750 | 29.04% |
| suite=core_mat, op=NORMALIZE, variant=minmax_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.606327 | 0.773642 | 0.7837 | 27.59% |
| suite=core_mat, op=NORMALIZE, variant=minmax_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.093673 | 0.119429 | 0.7843 | 27.50% |
