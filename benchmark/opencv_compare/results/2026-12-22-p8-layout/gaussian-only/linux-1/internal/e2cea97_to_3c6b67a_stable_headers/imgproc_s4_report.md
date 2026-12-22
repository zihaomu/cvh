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
- Legacy failures / compared: `3 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `3 / 204`
- Geomean speedup: `0.9989`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.672617 | 0.744739 | 0.9032 | 10.72% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.274621 | 0.299929 | 0.9156 | 9.22% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.275085 | 0.300030 | 0.9169 | 9.07% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040036 | 0.042662 | 0.9384 | 6.56% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.022837 | 0.024265 | 0.9411 | 6.25% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.373583 | 0.391157 | 0.9551 | 4.70% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.005474 | 0.005728 | 0.9557 | 4.64% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_3, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000613 | 0.000632 | 0.9699 | 3.10% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.018033 | 0.018567 | 0.9712 | 2.96% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.844535 | 0.869400 | 0.9714 | 2.94% |
| suite=imgproc, op=BLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.088680 | 0.090756 | 0.9771 | 2.34% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.055139 | 0.056381 | 0.9780 | 2.25% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.567148 | 0.577834 | 0.9815 | 1.88% |
| suite=imgproc, op=PYR_DOWN, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.038336 | 0.039038 | 0.9820 | 1.83% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.088843 | 0.090460 | 0.9821 | 1.82% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.103429 | 0.105160 | 0.9835 | 1.67% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.351950 | 0.357090 | 0.9856 | 1.46% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.018875 | 0.019072 | 0.9897 | 1.04% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.060089 | 0.060706 | 0.9898 | 1.03% |
| suite=imgproc, op=PYR_DOWN, variant=PUBLIC_RECREATE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=recreate | 0.037527 | 0.037880 | 0.9907 | 0.94% |
