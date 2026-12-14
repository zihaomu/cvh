# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-recovery-evidence/internal/5aded64_to_554e825_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-p8-recovery-evidence/internal/5aded64_to_554e825_stable_headers/imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `13`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0081`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=PYR_UP, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.010546 | 0.012660 | 0.8330 | 20.05% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.196069 | 0.227952 | 0.8601 | 16.26% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.412917 | 0.462450 | 0.8929 | 12.00% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.226629 | 0.252746 | 0.8967 | 11.52% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 3.800912 | 4.200533 | 0.9049 | 10.51% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.059567 | 0.065167 | 0.9141 | 9.40% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.171227 | 0.187290 | 0.9142 | 9.38% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.032613 | 0.035604 | 0.9160 | 9.17% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.336400 | 0.366000 | 0.9191 | 8.80% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.118154 | 0.128294 | 0.9210 | 8.58% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.560700 | 0.607269 | 0.9233 | 8.31% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.019540 | 0.021117 | 0.9253 | 8.07% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.390885 | 0.422179 | 0.9259 | 8.01% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.061231 | 0.066123 | 0.9260 | 7.99% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.019313 | 1.100469 | 0.9263 | 7.96% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.078412 | 0.084515 | 0.9278 | 7.78% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.084800 | 0.091260 | 0.9292 | 7.62% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.084450 | 0.090817 | 0.9299 | 7.54% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.058915 | 0.063335 | 0.9302 | 7.50% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.152150 | 0.163108 | 0.9328 | 7.20% |
