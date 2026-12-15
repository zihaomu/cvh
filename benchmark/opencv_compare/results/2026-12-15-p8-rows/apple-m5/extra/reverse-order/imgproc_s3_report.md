# Internal Benchmark Regression: imgproc

- Baseline CSV: `imgproc_s3_baseline.csv`
- Current CSV: `imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `37`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2638`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.090985 | 0.227065 | 0.4007 | 149.56% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.585671 | 1.287554 | 0.4549 | 119.84% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.265240 | 0.563985 | 0.4703 | 112.63% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.546335 | 1.063121 | 0.5139 | 94.59% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 11.205600 | 21.799556 | 0.5140 | 94.54% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.516815 | 0.988525 | 0.5228 | 91.27% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.199069 | 0.374523 | 0.5315 | 88.14% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.115317 | 3.841406 | 0.5507 | 81.60% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_2, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000146 | 0.000250 | 0.5840 | 71.23% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.013273 | 0.022590 | 0.5876 | 70.20% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.077123 | 0.111671 | 0.6906 | 44.80% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 20.047742 | 27.916708 | 0.7181 | 39.25% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.069710 | 0.095665 | 0.7287 | 37.23% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 3.861900 | 5.279065 | 0.7315 | 36.70% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_3, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000231 | 0.000308 | 0.7500 | 33.33% |
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.014560 | 0.019035 | 0.7649 | 30.73% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.008119 | 0.010469 | 0.7755 | 28.94% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 37.979342 | 48.717567 | 0.7796 | 28.27% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.037285 | 0.047531 | 0.7844 | 27.48% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.119717 | 0.150133 | 0.7974 | 25.41% |
