# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/e2cea97_to_1a48656_stable_headers/imgproc_s6_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_1a48656_stable_headers/imgproc_s6_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `1a48656edd0d9dd809c849fcbfb4aa93819dfa45`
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
- Geomean speedup: `1.0010`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.022847 | 0.024637 | 0.9273 | 7.83% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011515 | 0.012346 | 0.9327 | 7.22% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.050768 | 0.053780 | 0.9440 | 5.93% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.016360 | 0.016754 | 0.9765 | 2.41% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.048165 | 0.049089 | 0.9812 | 1.92% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.131038 | 0.133428 | 0.9821 | 1.82% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.111384 | 0.113169 | 0.9842 | 1.60% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 14.297608 | 14.515078 | 0.9850 | 1.52% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.702115 | 1.725922 | 0.9862 | 1.40% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_2, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000144 | 0.000146 | 0.9863 | 1.39% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 6.354626 | 6.439034 | 0.9869 | 1.33% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.098576 | 0.099841 | 0.9873 | 1.28% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.048979 | 0.049584 | 0.9878 | 1.24% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040690 | 0.041173 | 0.9883 | 1.19% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 3.816410 | 3.857173 | 0.9894 | 1.07% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.383726 | 0.387606 | 0.9900 | 1.01% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.145161 | 0.146619 | 0.9901 | 1.00% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.372018 | 0.375490 | 0.9908 | 0.93% |
| suite=imgproc, op=BLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.099333 | 0.100234 | 0.9910 | 0.91% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.164453 | 0.165899 | 0.9913 | 0.88% |
