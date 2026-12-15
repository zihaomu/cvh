# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-arm-squares-evidence/internal/5aded64_to_742cfe4_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-p8-arm-squares-evidence/internal/5aded64_to_742cfe4_stable_headers/imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `14`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0401`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 11.075517 | 15.014435 | 0.7377 | 35.56% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.665646 | 2.145271 | 0.7764 | 28.80% |
| suite=imgproc, op=PYR_DOWN, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.066587 | 0.084644 | 0.7867 | 27.12% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 28.046833 | 35.332035 | 0.7938 | 25.98% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.098029 | 0.116058 | 0.8447 | 18.39% |
| suite=imgproc, op=CONVERT_MAPS, variant=F32_PAIR_TO_FIXED, depth=CV_16S, channels=2, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.747081 | 0.880087 | 0.8489 | 17.80% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.101792 | 2.417912 | 0.8693 | 15.04% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.373190 | 2.716208 | 0.8737 | 14.45% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 4.533506 | 5.047090 | 0.8982 | 11.33% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.444046 | 2.677085 | 0.9130 | 9.53% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.515988 | 0.562250 | 0.9177 | 8.97% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.466381 | 2.677608 | 0.9211 | 8.56% |
| suite=imgproc, op=DEMOSAICING, variant=BAYER_BG_TO_BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 3.403565 | 3.693621 | 0.9215 | 8.52% |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.616942 | 2.836615 | 0.9226 | 8.39% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.012656 | 0.013633 | 0.9283 | 7.72% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.035696 | 0.038202 | 0.9344 | 7.02% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.202000 | 0.215327 | 0.9381 | 6.60% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.198492 | 0.211298 | 0.9394 | 6.45% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.046017 | 0.048831 | 0.9424 | 6.12% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.568902 | 0.603379 | 0.9429 | 6.06% |
