# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-residual-evidence/internal/5aded64_to_bb1364a_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-p8-residual-evidence/internal/5aded64_to_bb1364a_stable_headers/imgproc_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `6`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0374`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.007227 | 0.015040 | 0.4805 | 108.11% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.010587 | 0.015821 | 0.6692 | 49.44% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.074223 | 0.104650 | 0.7092 | 40.99% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.086469 | 0.106410 | 0.8126 | 23.06% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 5.507452 | 6.102767 | 0.9025 | 10.81% |
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.008429 | 0.009267 | 0.9096 | 9.94% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.102969 | 0.110508 | 0.9318 | 7.32% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.204833 | 0.219458 | 0.9334 | 7.14% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.971529 | 1.037062 | 0.9368 | 6.75% |
| suite=imgproc, op=DEMOSAICING, variant=BAYER_BG_TO_BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.458623 | 0.485683 | 0.9443 | 5.90% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.441121 | 0.466490 | 0.9456 | 5.75% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.019156 | 0.020235 | 0.9467 | 5.63% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.115762 | 0.121433 | 0.9533 | 4.90% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.015065 | 0.015702 | 0.9594 | 4.23% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.339069 | 0.353152 | 0.9601 | 4.15% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.259404 | 0.270031 | 0.9606 | 4.10% |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.142258 | 1.189031 | 0.9607 | 4.09% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.086992 | 0.090427 | 0.9620 | 3.95% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.257312 | 0.267242 | 0.9628 | 3.86% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.081760 | 0.084721 | 0.9650 | 3.62% |
