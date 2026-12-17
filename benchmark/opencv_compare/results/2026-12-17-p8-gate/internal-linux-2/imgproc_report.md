# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-evidence/internal/742cfe4_to_21e49d7_stable_headers/imgproc_current.csv`
- Revisions: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1` → `21e49d76cf6e0156f7ac95f43db1ffc613289d9d`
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
- Geomean speedup: `0.9989`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.026843 | 0.029091 | 0.9227 | 8.37% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 1.155244 | 1.231196 | 0.9383 | 6.57% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.106597 | 0.112417 | 0.9482 | 5.46% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.049541 | 0.051958 | 0.9535 | 4.88% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.107226 | 0.112383 | 0.9541 | 4.81% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.146935 | 0.151708 | 0.9685 | 3.25% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.054224 | 0.055956 | 0.9690 | 3.19% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.025124 | 0.025916 | 0.9694 | 3.15% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.043096 | 0.044346 | 0.9718 | 2.90% |
| suite=imgproc, op=CONVERT_MAPS, variant=F32_PAIR_TO_FIXED, depth=CV_16S, channels=2, layout=continuous, shape=640x480, allocation_mode=reuse | 0.235176 | 0.241477 | 0.9739 | 2.68% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.488778 | 0.500992 | 0.9756 | 2.50% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.257149 | 0.263533 | 0.9758 | 2.48% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011533 | 0.011807 | 0.9768 | 2.38% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 40.301585 | 41.159854 | 0.9791 | 2.13% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 17.904049 | 18.270777 | 0.9799 | 2.05% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.299682 | 0.305816 | 0.9799 | 2.05% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.341233 | 0.348076 | 0.9803 | 2.01% |
| suite=imgproc, op=FILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.099270 | 0.101149 | 0.9814 | 1.89% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 5.983055 | 6.092658 | 0.9820 | 1.83% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 6.316012 | 6.427258 | 0.9827 | 1.76% |
