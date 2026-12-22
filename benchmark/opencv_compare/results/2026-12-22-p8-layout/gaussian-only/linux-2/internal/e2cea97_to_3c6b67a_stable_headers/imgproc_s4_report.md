# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/imgproc_s4_baseline.csv`
- Current CSV: `build-evidence/internal/e2cea97_to_3c6b67a_stable_headers/imgproc_s4_current.csv`
- Revisions: `e2cea977de99cd6e6da2c6bad7d2bf55ed6b62b4` → `3c6b67ae0a2f4658acda0e5aad93164746ccf75b`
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
- Geomean speedup: `1.0023`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000005 | 0.000006 | 0.8333 | 20.00% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.134029 | 0.145944 | 0.9184 | 8.89% |
| suite=imgproc, op=PYR_DOWN, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.001038 | 0.001099 | 0.9445 | 5.88% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.020977 | 0.022177 | 0.9459 | 5.72% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.043531 | 0.045435 | 0.9581 | 4.37% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.175714 | 0.182345 | 0.9636 | 3.77% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.008149 | 0.008410 | 0.9690 | 3.20% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.033793 | 0.034806 | 0.9709 | 3.00% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.208187 | 0.214283 | 0.9716 | 2.93% |
| suite=imgproc, op=PYR_DOWN, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.049597 | 0.050902 | 0.9744 | 2.63% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.203229 | 0.208268 | 0.9758 | 2.48% |
| suite=imgproc, op=DEMOSAICING, variant=BAYER_BG_TO_BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.337846 | 2.394707 | 0.9763 | 2.43% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.210876 | 0.215689 | 0.9777 | 2.28% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.034301 | 0.035026 | 0.9793 | 2.11% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.062879 | 0.064205 | 0.9793 | 2.11% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 26.002186 | 26.548807 | 0.9794 | 2.10% |
| suite=imgproc, op=CONVERT_MAPS, variant=F32_PAIR_TO_FIXED, depth=CV_16S, channels=2, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.898532 | 0.913244 | 0.9839 | 1.64% |
| suite=imgproc, op=FILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.115255 | 0.116809 | 0.9867 | 1.35% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.390050 | 0.394507 | 0.9887 | 1.14% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.078869 | 0.079762 | 0.9888 | 1.13% |
