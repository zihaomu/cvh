# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/imgproc_s6_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_a2e1c7f_stable_headers/imgproc_s6_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `29 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `29 / 204`
- Geomean speedup: `1.0021`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | precomputed_lut | scalar |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | fixed_coordinate_block | avx2 |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | fixed_coordinate_block | scalar |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | precomputed_lut | scalar |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | fixed_coordinate_block | avx2 |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | fixed_coordinate_block | scalar |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | precomputed_lut | scalar |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | fixed_coordinate_block | avx2 |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | fixed_coordinate_block | scalar |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000004 | 0.000005 | 0.8000 | 25.00% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.414535 | 0.499138 | 0.8305 | 20.41% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.048085 | 0.057774 | 0.8323 | 20.15% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.398111 | 0.476062 | 0.8363 | 19.58% |
| suite=imgproc, op=APPROX_POLY_DP, variant=EPS_1_CLOSED, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.165425 | 0.197696 | 0.8368 | 19.51% |
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.001958 | 0.002285 | 0.8569 | 16.70% |
| suite=imgproc, op=ARC_LENGTH, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.005865 | 0.006842 | 0.8572 | 16.66% |
| suite=imgproc, op=CONTOUR_AREA, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.002612 | 0.003047 | 0.8572 | 16.65% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_0, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000333 | 0.000388 | 0.8582 | 16.52% |
| suite=imgproc, op=BOUNDING_RECT, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000498 | 0.000580 | 0.8586 | 16.47% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000256 | 0.000298 | 0.8591 | 16.41% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_3, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000384 | 0.000446 | 0.8610 | 16.15% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_2, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000132 | 0.000153 | 0.8627 | 15.91% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_0, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.387079 | 1.587943 | 0.8735 | 14.48% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 2.809137 | 3.199055 | 0.8781 | 13.88% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.098982 | 0.112577 | 0.8792 | 13.73% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.107862 | 0.122446 | 0.8809 | 13.52% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 1.411952 | 1.602177 | 0.8813 | 13.47% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 2.816834 | 3.192502 | 0.8823 | 13.34% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.043669 | 0.049405 | 0.8839 | 13.14% |
