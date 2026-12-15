# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-arm-squares-evidence/internal/5aded64_to_742cfe4_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-p8-arm-squares-evidence/internal/5aded64_to_742cfe4_stable_headers/imgproc_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `9`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.1061`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.049940 | 0.057592 | 0.8671 | 15.32% |
| suite=imgproc, op=PYR_DOWN, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.055342 | 0.063098 | 0.8771 | 14.01% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.535344 | 0.601738 | 0.8897 | 12.40% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.030235 | 0.033894 | 0.8920 | 12.10% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.545575 | 0.602148 | 0.9060 | 10.37% |
| suite=imgproc, op=PYR_DOWN, variant=PUBLIC_RECREATE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=recreate | 0.058158 | 0.064015 | 0.9085 | 10.07% |
| suite=imgproc, op=PYR_UP, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.012800 | 0.013925 | 0.9192 | 8.79% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.078652 | 0.085154 | 0.9236 | 8.27% |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.043346 | 0.046892 | 0.9244 | 8.18% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011187 | 0.012050 | 0.9284 | 7.71% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.007229 | 0.007769 | 0.9305 | 7.47% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.074890 | 0.080058 | 0.9354 | 6.90% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.968475 | 1.017767 | 0.9516 | 5.09% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.220512 | 0.231446 | 0.9528 | 4.96% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.450917 | 0.471727 | 0.9559 | 4.62% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.501848 | 0.523465 | 0.9587 | 4.31% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 1.990463 | 2.074771 | 0.9594 | 4.24% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.190565 | 0.197002 | 0.9673 | 3.38% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 4.287640 | 4.365442 | 0.9822 | 1.81% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.192125 | 0.195354 | 0.9835 | 1.68% |
