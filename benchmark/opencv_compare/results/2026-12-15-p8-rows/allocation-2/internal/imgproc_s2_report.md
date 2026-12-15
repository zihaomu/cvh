# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/401ce9c_to_9c643e1_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-evidence/internal/401ce9c_to_9c643e1_stable_headers/imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9980`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.005454 | 0.005934 | 0.9191 | 8.80% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 4.142821 | 4.380770 | 0.9457 | 5.74% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 1.409536 | 1.486606 | 0.9482 | 5.47% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 9.596924 | 10.114380 | 0.9488 | 5.39% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.380139 | 0.400054 | 0.9502 | 5.24% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.298326 | 0.312037 | 0.9561 | 4.60% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.300272 | 0.312708 | 0.9602 | 4.14% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 13.613049 | 14.173503 | 0.9605 | 4.12% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 6.259675 | 6.511128 | 0.9614 | 4.02% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.293370 | 2.380762 | 0.9633 | 3.81% |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 4.343102 | 4.497409 | 0.9657 | 3.55% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.050855 | 0.052233 | 0.9736 | 2.71% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.051091 | 0.052309 | 0.9767 | 2.38% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 10.050183 | 10.279768 | 0.9777 | 2.28% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.117183 | 0.119825 | 0.9780 | 2.25% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 10.059033 | 10.278933 | 0.9786 | 2.19% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.340271 | 0.347037 | 0.9805 | 1.99% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.018342 | 0.018702 | 0.9808 | 1.96% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.228983 | 0.233240 | 0.9817 | 1.86% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.072745 | 0.073761 | 0.9862 | 1.40% |
