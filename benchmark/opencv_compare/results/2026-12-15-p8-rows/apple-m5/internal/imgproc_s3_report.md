# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-allocation-evidence/internal/5aded64_to_57a4df8_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-p8-allocation-evidence/internal/5aded64_to_57a4df8_stable_headers/imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `66`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9831`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000162 | 0.000217 | 0.7465 | 33.95% |
| suite=imgproc, op=BOUNDING_RECT, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000392 | 0.000521 | 0.7524 | 32.91% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.059329 | 0.078812 | 0.7528 | 32.84% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 2.655677 | 3.505319 | 0.7576 | 31.99% |
| suite=imgproc, op=APPROX_POLY_DP, variant=EPS_1_CLOSED, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.155569 | 0.204525 | 0.7606 | 31.47% |
| suite=imgproc, op=CONTOUR_AREA, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.002587 | 0.003400 | 0.7609 | 31.43% |
| suite=imgproc, op=ARC_LENGTH, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.002612 | 0.003425 | 0.7626 | 31.13% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.025554 | 0.033496 | 0.7629 | 31.08% |
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.009085 | 0.011894 | 0.7638 | 30.92% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.203154 | 0.265340 | 0.7656 | 30.61% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_3, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000144 | 0.000188 | 0.7660 | 30.56% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_0, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000154 | 0.000200 | 0.7700 | 29.87% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.023171 | 0.029973 | 0.7731 | 29.36% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_2, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000092 | 0.000119 | 0.7731 | 29.35% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_2, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.409679 | 1.807273 | 0.7800 | 28.20% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_0, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.522112 | 1.940915 | 0.7842 | 27.51% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.423860 | 3.088158 | 0.7849 | 27.41% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.390579 | 0.493065 | 0.7921 | 26.24% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.174560 | 0.220340 | 0.7922 | 26.23% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.061654 | 0.077746 | 0.7930 | 26.10% |
