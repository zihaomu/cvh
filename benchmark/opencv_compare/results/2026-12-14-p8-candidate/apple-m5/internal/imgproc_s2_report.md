# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-gemm-evidence/internal/5aded64_to_0216f4a_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-p8-gemm-evidence/internal/5aded64_to_0216f4a_stable_headers/imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `28`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0012`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.408319 | 0.487369 | 0.8378 | 19.36% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.004773 | 0.005606 | 0.8514 | 17.45% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.033085 | 0.038777 | 0.8532 | 17.20% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.004698 | 0.005471 | 0.8587 | 16.45% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011158 | 0.012952 | 0.8615 | 16.08% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.113335 | 0.131044 | 0.8649 | 15.63% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.039704 | 0.045885 | 0.8653 | 15.57% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 6.752490 | 7.789794 | 0.8668 | 15.36% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.092069 | 0.105944 | 0.8690 | 15.07% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.006744 | 0.007756 | 0.8695 | 15.01% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.030600 | 0.035152 | 0.8705 | 14.88% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.069758 | 0.080110 | 0.8708 | 14.84% |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 1.834340 | 2.105296 | 0.8713 | 14.77% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.039962 | 0.045717 | 0.8741 | 14.40% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.313200 | 0.357429 | 0.8763 | 14.12% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.044829 | 0.050810 | 0.8823 | 13.34% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.060560 | 0.068027 | 0.8902 | 12.33% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.197198 | 0.219008 | 0.9004 | 11.06% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.802094 | 0.888481 | 0.9028 | 10.77% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.341867 | 0.374729 | 0.9123 | 9.61% |
