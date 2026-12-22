# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/e2cea97_to_fd29f29_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_fd29f29_stable_headers/imgproc_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `6 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `6 / 204`
- Geomean speedup: `1.0023`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.016362 | 0.038183 | 0.4285 | 133.36% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.102397 | 0.186659 | 0.5486 | 82.29% |
| suite=imgproc, op=BOUNDING_RECT, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000372 | 0.000494 | 0.7530 | 32.80% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.911313 | 1.040274 | 0.8760 | 14.15% |
| suite=imgproc, op=CVTCOLOR, variant=YUV2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.212044 | 0.232077 | 0.9137 | 9.45% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.148379 | 2.348771 | 0.9147 | 9.33% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.002994 | 0.003210 | 0.9327 | 7.21% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.022692 | 0.024319 | 0.9331 | 7.17% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.616327 | 0.655015 | 0.9409 | 6.28% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.553862 | 0.586588 | 0.9442 | 5.91% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.297151 | 0.311063 | 0.9553 | 4.68% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.266610 | 0.278441 | 0.9575 | 4.44% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 3.024929 | 3.134852 | 0.9649 | 3.63% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.046524 | 0.048133 | 0.9666 | 3.46% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.200835 | 0.207126 | 0.9696 | 3.13% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.012681 | 0.013064 | 0.9707 | 3.02% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.186816 | 0.192314 | 0.9714 | 2.94% |
| suite=imgproc, op=PYR_DOWN, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.000743 | 0.000764 | 0.9725 | 2.83% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 29.636191 | 30.452693 | 0.9732 | 2.76% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_2, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000163 | 0.000167 | 0.9760 | 2.45% |
