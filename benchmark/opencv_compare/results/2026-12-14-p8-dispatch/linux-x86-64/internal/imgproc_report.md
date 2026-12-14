# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/5aded64_to_8bcf50b_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_8bcf50b_stable_headers/imgproc_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `3`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0511`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000005 | 0.000006 | 0.8333 | 20.00% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.261425 | 0.288507 | 0.9061 | 10.36% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.061758 | 0.067409 | 0.9162 | 9.15% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.385089 | 0.415161 | 0.9276 | 7.81% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.007859 | 0.008470 | 0.9279 | 7.77% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.353067 | 0.379875 | 0.9294 | 7.59% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 6.563607 | 7.013295 | 0.9359 | 6.85% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.146097 | 0.155636 | 0.9387 | 6.53% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.076467 | 0.080513 | 0.9497 | 5.29% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.185036 | 0.193568 | 0.9559 | 4.61% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.031631 | 0.032616 | 0.9698 | 3.11% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.652202 | 0.668392 | 0.9758 | 2.48% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.401424 | 0.410918 | 0.9769 | 2.37% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.073262 | 0.074963 | 0.9773 | 2.32% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.311527 | 0.318489 | 0.9781 | 2.23% |
| suite=imgproc, op=PYR_DOWN, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.048882 | 0.049947 | 0.9787 | 2.18% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 54.612023 | 55.686614 | 0.9807 | 1.97% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 26.641186 | 27.140895 | 0.9816 | 1.88% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 26.680298 | 27.158516 | 0.9824 | 1.79% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 7.983873 | 8.123473 | 0.9828 | 1.75% |
