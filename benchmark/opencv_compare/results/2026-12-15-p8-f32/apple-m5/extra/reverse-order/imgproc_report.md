# Internal Benchmark Regression: imgproc

- Baseline CSV: `imgproc_baseline.csv`
- Current CSV: `imgproc_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0403`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.093371 | 0.110400 | 0.8458 | 18.24% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.042800 | 0.046025 | 0.9299 | 7.54% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.579717 | 2.773963 | 0.9300 | 7.53% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.007158 | 0.007587 | 0.9435 | 5.99% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.042638 | 0.045048 | 0.9465 | 5.65% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2RGBA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.021433 | 0.022533 | 0.9512 | 5.13% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.120956 | 0.126881 | 0.9533 | 4.90% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.062658 | 1.111190 | 0.9563 | 4.57% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 2.092992 | 2.188256 | 0.9565 | 4.55% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.047294 | 0.049412 | 0.9571 | 4.48% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.243123 | 0.253481 | 0.9591 | 4.26% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.032517 | 0.033875 | 0.9599 | 4.18% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGRA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015971 | 0.016633 | 0.9602 | 4.15% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 6.975002 | 7.254462 | 0.9615 | 4.01% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.097323 | 0.101104 | 0.9626 | 3.89% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.005060 | 0.005252 | 0.9634 | 3.79% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.035604 | 0.036944 | 0.9637 | 3.76% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.194217 | 0.201156 | 0.9655 | 3.57% |
| suite=imgproc, op=CVTCOLOR, variant=RGBA2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.021227 | 0.021975 | 0.9660 | 3.52% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011844 | 0.012254 | 0.9665 | 3.46% |
