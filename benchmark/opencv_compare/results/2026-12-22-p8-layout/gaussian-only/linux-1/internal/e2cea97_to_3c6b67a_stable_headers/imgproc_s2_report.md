# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/imgproc_s2_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `1 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `1 / 204`
- Geomean speedup: `1.0003`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=BOUNDING_RECT, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000451 | 0.000578 | 0.7803 | 28.16% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.369846 | 0.391149 | 0.9455 | 5.76% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.073205 | 0.075490 | 0.9697 | 3.12% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.073799 | 0.075568 | 0.9766 | 2.40% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 3.603072 | 3.680390 | 0.9790 | 2.15% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.048652 | 0.049641 | 0.9801 | 2.03% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.018862 | 0.019202 | 0.9823 | 1.80% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.068258 | 0.069382 | 0.9838 | 1.65% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 3.381151 | 3.428993 | 0.9860 | 1.41% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.022747 | 0.023056 | 0.9866 | 1.36% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.512281 | 0.518500 | 0.9880 | 1.21% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.118554 | 0.119971 | 0.9882 | 1.20% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.831135 | 2.862721 | 0.9890 | 1.12% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.089434 | 0.090300 | 0.9904 | 0.97% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.103204 | 0.104161 | 0.9908 | 0.93% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 13.669795 | 13.796531 | 0.9908 | 0.93% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.172576 | 0.174167 | 0.9909 | 0.92% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.042185 | 0.042573 | 0.9909 | 0.92% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.099521 | 0.100416 | 0.9911 | 0.90% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.080457 | 0.081160 | 0.9913 | 0.87% |
