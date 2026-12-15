# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/5aded64_to_742cfe4_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_742cfe4_stable_headers/imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0607`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000005 | 0.000006 | 0.8333 | 20.00% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.122242 | 0.128168 | 0.9538 | 4.85% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 2.201969 | 2.299029 | 0.9578 | 4.41% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.705503 | 0.734205 | 0.9609 | 4.07% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.384129 | 0.394442 | 0.9739 | 2.68% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.062320 | 0.063744 | 0.9777 | 2.28% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.052558 | 0.053605 | 0.9805 | 1.99% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015249 | 0.015534 | 0.9817 | 1.87% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.216265 | 0.219626 | 0.9847 | 1.55% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.494189 | 0.501061 | 0.9863 | 1.39% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 3.512324 | 3.546342 | 0.9904 | 0.97% |
| suite=imgproc, op=BLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.126977 | 0.127868 | 0.9930 | 0.70% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000323 | 0.000325 | 0.9938 | 0.62% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.962208 | 2.979843 | 0.9941 | 0.60% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 4.391743 | 4.416757 | 0.9943 | 0.57% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.212906 | 0.214075 | 0.9945 | 0.55% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.182649 | 0.183627 | 0.9947 | 0.54% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.327306 | 0.328896 | 0.9952 | 0.49% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.192049 | 0.192981 | 0.9952 | 0.49% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 1.241378 | 1.247190 | 0.9953 | 0.47% |
