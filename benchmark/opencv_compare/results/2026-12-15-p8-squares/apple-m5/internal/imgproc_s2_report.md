# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-rows-evidence/internal/5aded64_to_898c8e0_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-p8-rows-evidence/internal/5aded64_to_898c8e0_stable_headers/imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `72`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9713`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.281098 | 0.386081 | 0.7281 | 37.35% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.526673 | 0.688042 | 0.7655 | 30.64% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.020158 | 0.025644 | 0.7861 | 27.22% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.123585 | 0.157133 | 0.7865 | 27.15% |
| suite=imgproc, op=CVTCOLOR, variant=YUV2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.146506 | 0.185862 | 0.7883 | 26.86% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 1.641117 | 2.080510 | 0.7888 | 26.77% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015094 | 0.019135 | 0.7888 | 26.77% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.087406 | 0.110765 | 0.7891 | 26.72% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.060960 | 0.077146 | 0.7902 | 26.55% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.162594 | 0.205333 | 0.7919 | 26.29% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.036581 | 0.046190 | 0.7920 | 26.27% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.087131 | 0.109896 | 0.7928 | 26.13% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.184423 | 0.232298 | 0.7939 | 25.96% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.180565 | 0.226823 | 0.7961 | 25.62% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.082231 | 0.103244 | 0.7965 | 25.55% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.438537 | 0.549958 | 0.7974 | 25.41% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.139327 | 0.174410 | 0.7988 | 25.18% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.037058 | 0.046335 | 0.7998 | 25.03% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.087004 | 0.107783 | 0.8072 | 23.88% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.069842 | 0.086413 | 0.8082 | 23.73% |
