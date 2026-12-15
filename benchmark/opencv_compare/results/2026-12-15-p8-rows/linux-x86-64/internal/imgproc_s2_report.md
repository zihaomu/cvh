# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/5aded64_to_57a4df8_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_57a4df8_stable_headers/imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `2`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0796`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.002594 | 0.003529 | 0.7351 | 36.04% |
| suite=imgproc, op=BOUNDING_RECT, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000370 | 0.000495 | 0.7475 | 33.78% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.967431 | 1.008352 | 0.9594 | 4.23% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 1.550473 | 1.608108 | 0.9642 | 3.72% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.148982 | 0.154124 | 0.9666 | 3.45% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.055754 | 0.057399 | 0.9713 | 2.95% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.043527 | 0.044777 | 0.9721 | 2.87% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 9.531269 | 9.800897 | 0.9725 | 2.83% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 17.060159 | 17.540286 | 0.9726 | 2.81% |
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.002385 | 0.002450 | 0.9735 | 2.73% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.408642 | 0.419727 | 0.9736 | 2.71% |
| suite=imgproc, op=APPROX_POLY_DP, variant=EPS_1_CLOSED, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.117167 | 0.119994 | 0.9764 | 2.41% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.901790 | 0.923119 | 0.9769 | 2.37% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.037722 | 0.038576 | 0.9779 | 2.26% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_0, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000227 | 0.000232 | 0.9784 | 2.20% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_3, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000480 | 0.000490 | 0.9796 | 2.08% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000257 | 0.000262 | 0.9809 | 1.95% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.302702 | 0.308298 | 0.9818 | 1.85% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 15.602963 | 15.888514 | 0.9820 | 1.83% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.083113 | 0.084482 | 0.9838 | 1.65% |
