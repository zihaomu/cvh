# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/6d17148_to_fd29f29_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-evidence/internal/6d17148_to_fd29f29_stable_headers/imgproc_s2_current.csv`
- Revisions: `6d17148c962f3d1c482004fb77861d9433c8211f` → `fd29f29a7b5e712da41b11998f8526cabfcc46c6`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `1 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `1 / 204`
- Geomean speedup: `1.0229`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | precomputed_lut | scalar |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | fixed_coordinate_block | avx2 |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | fixed_coordinate_block | scalar |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | precomputed_lut | scalar |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | fixed_coordinate_block | avx2 |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | fixed_coordinate_block | scalar |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | precomputed_lut | scalar |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | fixed_coordinate_block | avx2 |
| suite=imgproc, op=REMAP, variant=FIXED_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | fixed_coordinate_block | scalar |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=PYR_DOWN, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.001015 | 0.001101 | 0.9219 | 8.47% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.755522 | 0.809192 | 0.9337 | 7.10% |
| suite=imgproc, op=PYR_UP, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.002463 | 0.002595 | 0.9491 | 5.36% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.576911 | 0.599691 | 0.9620 | 3.95% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.234795 | 0.243753 | 0.9632 | 3.82% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_0, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000469 | 0.000485 | 0.9670 | 3.41% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.131664 | 0.135694 | 0.9703 | 3.06% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.208082 | 0.213766 | 0.9734 | 2.73% |
| suite=imgproc, op=PYR_DOWN, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 0.048463 | 0.049759 | 0.9740 | 2.67% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.139236 | 0.142935 | 0.9741 | 2.66% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.812061 | 0.830975 | 0.9772 | 2.33% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.207978 | 0.211829 | 0.9818 | 1.85% |
| suite=imgproc, op=CVTCOLOR, variant=YUV2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.349097 | 0.355283 | 0.9826 | 1.77% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.142344 | 0.144617 | 0.9843 | 1.60% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 5.014321 | 5.093042 | 0.9845 | 1.57% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.184502 | 0.187297 | 0.9851 | 1.51% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.233484 | 0.236973 | 0.9853 | 1.49% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.050091 | 0.050793 | 0.9862 | 1.40% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.231707 | 0.234897 | 0.9864 | 1.38% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.276082 | 0.279589 | 0.9875 | 1.27% |
