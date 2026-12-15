# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-rows-evidence/internal/5aded64_to_898c8e0_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-p8-rows-evidence/internal/5aded64_to_898c8e0_stable_headers/imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `13`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0398`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=FILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.058192 | 0.067054 | 0.8678 | 15.23% |
| suite=imgproc, op=BLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.127935 | 0.146767 | 0.8717 | 14.72% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.118517 | 0.135927 | 0.8719 | 14.69% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.014740 | 0.016856 | 0.8745 | 14.36% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.079244 | 0.090600 | 0.8747 | 14.33% |
| suite=imgproc, op=BLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.068990 | 0.078777 | 0.8758 | 14.19% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.090412 | 0.102683 | 0.8805 | 13.57% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.015583 | 0.017225 | 0.9047 | 10.54% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.398377 | 0.436219 | 0.9132 | 9.50% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.118954 | 0.129608 | 0.9178 | 8.96% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.126840 | 0.137700 | 0.9211 | 8.56% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.118877 | 0.128796 | 0.9230 | 8.34% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.008719 | 1.090373 | 0.9251 | 8.09% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.178360 | 0.192565 | 0.9262 | 7.96% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.097835 | 0.105596 | 0.9265 | 7.93% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.105908 | 0.114229 | 0.9272 | 7.86% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.220446 | 0.237677 | 0.9275 | 7.82% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.032240 | 0.034735 | 0.9282 | 7.74% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.020292 | 0.021733 | 0.9337 | 7.10% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.033531 | 0.035821 | 0.9361 | 6.83% |
