# Internal Benchmark Regression: imgproc

- Baseline CSV: `imgproc_s2_baseline.csv`
- Current CSV: `imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `58`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9897`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.186300 | 4.017056 | 0.5443 | 83.74% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_1, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.645719 | 2.540054 | 0.6479 | 54.34% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 28.187054 | 42.371354 | 0.6652 | 50.32% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.095625 | 0.142746 | 0.6699 | 49.28% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_0, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.578021 | 2.334042 | 0.6761 | 47.91% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.601935 | 0.875917 | 0.6872 | 45.52% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.253540 | 0.364390 | 0.6958 | 43.72% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.545394 | 0.777567 | 0.7014 | 42.57% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.202017 | 0.287735 | 0.7021 | 42.43% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.201558 | 0.287004 | 0.7023 | 42.39% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.093812 | 0.131625 | 0.7127 | 40.31% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 11.615787 | 16.278079 | 0.7136 | 40.14% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.272625 | 0.379763 | 0.7179 | 39.30% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.038300 | 0.053150 | 0.7206 | 38.77% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.066221 | 0.091271 | 0.7255 | 37.83% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.125848 | 0.173215 | 0.7265 | 37.64% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.647077 | 2.264319 | 0.7274 | 37.47% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.097565 | 0.131223 | 0.7435 | 34.50% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 13.003927 | 17.340877 | 0.7499 | 33.35% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 7.266113 | 9.659731 | 0.7522 | 32.94% |
