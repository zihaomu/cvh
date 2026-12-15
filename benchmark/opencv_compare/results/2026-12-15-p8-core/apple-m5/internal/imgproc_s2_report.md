# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-core-evidence/internal/5aded64_to_a3b06a7_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-p8-core-evidence/internal/5aded64_to_a3b06a7_stable_headers/imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `5`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0381`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.094656 | 0.117427 | 0.8061 | 24.06% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.060192 | 0.071592 | 0.8408 | 18.94% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.440994 | 0.491000 | 0.8982 | 11.34% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 7.101735 | 7.850288 | 0.9046 | 10.54% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.984821 | 1.073635 | 0.9173 | 9.02% |
| suite=imgproc, op=PYR_UP, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.012848 | 0.013842 | 0.9282 | 7.74% |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.632681 | 0.672479 | 0.9408 | 6.29% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.240825 | 0.255938 | 0.9410 | 6.28% |
| suite=imgproc, op=PYR_UP, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.408125 | 0.428815 | 0.9518 | 5.07% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.065238 | 0.068183 | 0.9568 | 4.51% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.090927 | 0.094660 | 0.9606 | 4.11% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.269873 | 0.280637 | 0.9616 | 3.99% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 16.072375 | 16.699129 | 0.9625 | 3.90% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.094779 | 0.098337 | 0.9638 | 3.75% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.354883 | 0.367854 | 0.9647 | 3.66% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.375206 | 0.388194 | 0.9665 | 3.46% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.254267 | 0.262429 | 0.9689 | 3.21% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.045546 | 0.046929 | 0.9705 | 3.04% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 4.640460 | 4.766283 | 0.9736 | 2.71% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.463556 | 0.474908 | 0.9761 | 2.45% |
