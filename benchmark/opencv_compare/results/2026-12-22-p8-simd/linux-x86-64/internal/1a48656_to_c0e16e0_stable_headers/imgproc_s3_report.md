# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/1a48656_to_c0e16e0_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-evidence/internal/1a48656_to_c0e16e0_stable_headers/imgproc_s3_current.csv`
- Revisions: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45` → `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `2 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `2 / 204`
- Geomean speedup: `1.0397`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.063102 | 0.074999 | 0.8414 | 18.85% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.002394 | 0.002624 | 0.9123 | 9.61% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 5.623593 | 6.030322 | 0.9326 | 7.23% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 2.519762 | 2.700648 | 0.9330 | 7.18% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.036483 | 0.037886 | 0.9630 | 3.85% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.044279 | 0.045930 | 0.9641 | 3.73% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.138583 | 0.142538 | 0.9723 | 2.85% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.234319 | 0.238823 | 0.9811 | 1.92% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.233848 | 0.238310 | 0.9813 | 1.91% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.108986 | 0.110994 | 0.9819 | 1.84% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.063838 | 0.064992 | 0.9822 | 1.81% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.118561 | 0.120658 | 0.9826 | 1.77% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.389008 | 0.395240 | 0.9842 | 1.60% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.122503 | 0.124158 | 0.9867 | 1.35% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.386945 | 0.391570 | 0.9882 | 1.20% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.097465 | 0.098578 | 0.9887 | 1.14% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.419565 | 0.424260 | 0.9889 | 1.12% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.020734 | 0.020963 | 0.9891 | 1.10% |
| suite=imgproc, op=CVTCOLOR, variant=RGB2RGBA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.290832 | 0.293836 | 0.9898 | 1.03% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.302157 | 0.305088 | 0.9904 | 0.97% |
