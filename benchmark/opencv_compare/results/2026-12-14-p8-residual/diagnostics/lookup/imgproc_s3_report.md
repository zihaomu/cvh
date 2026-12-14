# Internal Benchmark Regression: imgproc

- Baseline CSV: `imgproc_s3_baseline.csv`
- Current CSV: `imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `64`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9791`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.035902 | 0.075356 | 0.4764 | 109.89% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.543488 | 0.795173 | 0.6835 | 46.31% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.045623 | 0.064162 | 0.7111 | 40.64% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.093154 | 0.129300 | 0.7204 | 38.80% |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 1.839033 | 2.522100 | 0.7292 | 37.14% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.032521 | 0.043604 | 0.7458 | 34.08% |
| suite=imgproc, op=DEMOSAICING, variant=BAYER_BG_TO_BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.517415 | 0.678212 | 0.7629 | 31.08% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.042548 | 0.055267 | 0.7699 | 29.89% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.071692 | 0.092688 | 0.7735 | 29.29% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.432763 | 0.555737 | 0.7787 | 28.42% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.062613 | 0.079242 | 0.7901 | 26.56% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.042906 | 0.054096 | 0.7931 | 26.08% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011694 | 0.014710 | 0.7950 | 25.79% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.007212 | 0.008840 | 0.8158 | 22.57% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.005067 | 0.006183 | 0.8195 | 22.02% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.527302 | 0.641850 | 0.8215 | 21.72% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.349850 | 0.418342 | 0.8363 | 19.58% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.087727 | 0.104575 | 0.8389 | 19.21% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.482594 | 0.570354 | 0.8461 | 18.19% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.197217 | 0.230710 | 0.8548 | 16.98% |
