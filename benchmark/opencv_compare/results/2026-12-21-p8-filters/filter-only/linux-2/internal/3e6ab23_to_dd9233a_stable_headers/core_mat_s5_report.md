# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/core_mat_s5_baseline.csv`
- Current CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/core_mat_s5_current.csv`
- Revisions: `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `17 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `17 / 716`
- Geomean speedup: `1.0000`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=ADD, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.390726 | 0.604463 | 0.6464 | 54.70% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.500649 | 0.770473 | 0.6498 | 53.89% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_8U, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.056636 | 0.071150 | 0.7960 | 25.63% |
| suite=core_mat, op=SCALE_ADD, variant=alpha_0_75, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.566436 | 0.699278 | 0.8100 | 23.45% |
| suite=core_mat, op=FLIP_ND, variant=axis_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.321214 | 0.393535 | 0.8162 | 22.51% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.310330 | 0.378949 | 0.8189 | 22.11% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.233313 | 1.466912 | 0.8408 | 18.94% |
| suite=core_mat, op=REDUCE, variant=axis_1_avg_f64_project_default, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.041888 | 0.049593 | 0.8446 | 18.39% |
| suite=core_mat, op=REDUCE_ARG_MIN, variant=axis_1_first, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=reuse | 0.102506 | 0.119750 | 0.8560 | 16.82% |
| suite=core_mat, op=SUBTRACT, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.399075 | 0.454864 | 0.8774 | 13.98% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.398677 | 0.454089 | 0.8780 | 13.90% |
| suite=core_mat, op=ABSDIFF, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.240491 | 0.268199 | 0.8967 | 11.52% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_masked, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.469697 | 0.520888 | 0.9017 | 10.90% |
| suite=core_mat, op=MAT_COPYTO, variant=continuous, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.208729 | 0.229653 | 0.9089 | 10.02% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.230007 | 0.250111 | 0.9196 | 8.74% |
| suite=core_mat, op=MAX, variant=mat_mat, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 0.227644 | 0.247317 | 0.9205 | 8.64% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.405742 | 0.440247 | 0.9216 | 8.50% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.379150 | 0.408488 | 0.9282 | 7.74% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.427929 | 0.460909 | 0.9284 | 7.71% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.352757 | 0.379208 | 0.9302 | 7.50% |
