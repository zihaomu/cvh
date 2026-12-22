# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/imgproc_s3_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `0`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `0 / 204`
- Legacy exit code: `0`
- Exact failures / timed pairs (diagnostic): `0 / 204`
- Geomean speedup: `1.0007`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.626387 | 2.786066 | 0.9427 | 6.08% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.370477 | 0.391208 | 0.9470 | 5.60% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.018071 | 0.018764 | 0.9631 | 3.83% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.005628 | 0.005803 | 0.9698 | 3.11% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.018873 | 0.019413 | 0.9722 | 2.86% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.072084 | 0.074025 | 0.9738 | 2.69% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040035 | 0.040941 | 0.9779 | 2.26% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.154788 | 0.158116 | 0.9790 | 2.15% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.340951 | 0.347976 | 0.9798 | 2.06% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.088815 | 0.090596 | 0.9803 | 2.01% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_2, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.275749 | 1.299597 | 0.9816 | 1.87% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.177413 | 0.180676 | 0.9819 | 1.84% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.102839 | 0.104356 | 0.9855 | 1.48% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000347 | 0.000352 | 0.9858 | 1.44% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.100545 | 0.101982 | 0.9859 | 1.43% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.053896 | 0.054653 | 0.9861 | 1.40% |
| suite=imgproc, op=BLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.089505 | 0.090726 | 0.9865 | 1.36% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.022678 | 0.022975 | 0.9871 | 1.31% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.315850 | 0.319896 | 0.9874 | 1.28% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.055601 | 0.056277 | 0.9880 | 1.22% |
