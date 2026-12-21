# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/imgproc_s5_baseline.csv`
- Current CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/imgproc_s5_current.csv`
- Revisions: `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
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
- Geomean speedup: `1.0378`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000004 | 0.000005 | 0.8000 | 25.00% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.024423 | 0.028108 | 0.8689 | 15.09% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.201646 | 0.223913 | 0.9006 | 11.04% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.404695 | 0.444372 | 0.9107 | 9.80% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.100704 | 0.110151 | 0.9142 | 9.38% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.025018 | 0.027317 | 0.9158 | 9.19% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 1.117890 | 1.199978 | 0.9316 | 7.34% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.053304 | 0.056841 | 0.9378 | 6.64% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.159317 | 0.166942 | 0.9543 | 4.79% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.111950 | 0.117307 | 0.9543 | 4.79% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.486240 | 0.502170 | 0.9683 | 3.28% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011521 | 0.011756 | 0.9800 | 2.04% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.039422 | 0.040215 | 0.9803 | 2.01% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.515794 | 0.526123 | 0.9804 | 2.00% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.048487 | 0.049439 | 0.9807 | 1.96% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_0, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000358 | 0.000365 | 0.9808 | 1.96% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.144018 | 0.146827 | 0.9809 | 1.95% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.049295 | 0.050231 | 0.9814 | 1.90% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 8.668011 | 8.830527 | 0.9816 | 1.87% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 8.674872 | 8.830442 | 0.9824 | 1.79% |
