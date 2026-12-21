# Internal Benchmark Regression: core_mat

- Baseline CSV: `build-evidence/internal/12a6998_to_256c6f0_stable_headers/core_mat_s3_baseline.csv`
- Current CSV: `build-evidence/internal/12a6998_to_256c6f0_stable_headers/core_mat_s3_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `256c6f038302d424705adbb6770e4c8c30dc849e`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `47 / 716`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `47 / 716`
- Geomean speedup: `1.0000`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=640x480C1, allocation_mode=none | 0.000051 | 0.000167 | 0.3054 | 227.45% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000053 | 0.000169 | 0.3136 | 218.87% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.254174 | 2.161294 | 0.5803 | 72.33% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.632061 | 2.439596 | 0.6690 | 49.48% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.617247 | 2.387179 | 0.6775 | 47.61% |
| suite=core_mat, op=REDUCE, variant=axis_0_sum2_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.423568 | 2.050772 | 0.6942 | 44.06% |
| suite=core_mat, op=NORMALIZE, variant=inf_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.118125 | 1.593546 | 0.7017 | 42.52% |
| suite=core_mat, op=REDUCE, variant=axis_0_avg_f64_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.249557 | 1.719359 | 0.7268 | 37.60% |
| suite=core_mat, op=NORMALIZE, variant=l2_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.364401 | 1.854662 | 0.7357 | 35.93% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.294451 | 1.675744 | 0.7725 | 29.46% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.251802 | 1.609773 | 0.7776 | 28.60% |
| suite=core_mat, op=NORMALIZE_APPLY_SCALE, variant=f32_to_f32_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.845099 | 1.086449 | 0.7779 | 28.56% |
| suite=core_mat, op=NORMALIZE, variant=l1_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.488421 | 1.891343 | 0.7870 | 27.07% |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.861626 | 1.071414 | 0.8042 | 24.35% |
| suite=core_mat, op=NORM, variant=inf_single_project_default, depth=CV_8U, channels=1, layout=continuous, shape=32x32C1, allocation_mode=none | 0.000051 | 0.000063 | 0.8095 | 23.53% |
| suite=core_mat, op=POW, variant=power_3_f32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.641793 | 0.790397 | 0.8120 | 23.15% |
| suite=core_mat, op=REDUCE, variant=axis_0_max_f64_project_default, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.544641 | 0.667905 | 0.8154 | 22.63% |
| suite=core_mat, op=NORMALIZE, variant=inf_threads_1, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 1.385868 | 1.699492 | 0.8155 | 22.63% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=recreate | 0.512827 | 0.620771 | 0.8261 | 21.05% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=1920x1080C1, allocation_mode=reuse | 0.656534 | 0.792895 | 0.8280 | 20.77% |
