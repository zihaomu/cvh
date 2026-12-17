# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-arm-scan-evidence/internal/5aded64_to_7040e28_stable_headers/imgproc_s5_baseline.csv`
- Current CSV: `build-p8-arm-scan-evidence/internal/5aded64_to_7040e28_stable_headers/imgproc_s5_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `7040e282de9bc79eeb7238676467f12172df0dcd`
- Data: `invalid`
- Checksum changes requiring review: `10`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `2 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `2 / 203`
- Geomean speedup: `1.0484`

## Invalid Evidence

- suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse invalid median_ms pair '0.000000' -> '0.000002'

## Checksum Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 11892399343957913142 | 18149611019876213314 |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 1905381309636228138 | 6949304227280471696 |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 624208532358152101 | 14606109113005688003 |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 14534093637638901934 | 10706122772084811549 |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 16038230030282982806 | 10433482931970309476 |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 14403818381271165507 | 17209149023895452649 |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 16547011814273516889 | 15548596052940003097 |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 3671855346442910967 | 1620914083883755435 |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2520827515198959199 | 12667788711438531461 |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 3730422799379841520 | 4266133789769712871 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.048185 | 0.087315 | 0.5519 | 81.21% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.063204 | 0.070577 | 0.8955 | 11.67% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.037860 | 0.040563 | 0.9334 | 7.14% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.049225 | 0.052594 | 0.9359 | 6.84% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.104823 | 0.111654 | 0.9388 | 6.52% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.098733 | 0.105096 | 0.9395 | 6.44% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.089250 | 0.094787 | 0.9416 | 6.20% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.013544 | 0.014308 | 0.9466 | 5.64% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.433685 | 0.457404 | 0.9481 | 5.47% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.647779 | 1.724610 | 0.9555 | 4.66% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 3.129050 | 3.272019 | 0.9563 | 4.57% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.302704 | 0.314673 | 0.9620 | 3.95% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000165 | 0.000171 | 0.9649 | 3.64% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.630600 | 0.649188 | 0.9714 | 2.95% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.571135 | 0.581771 | 0.9817 | 1.86% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.038354 | 0.039052 | 0.9821 | 1.82% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.067458 | 0.068460 | 0.9854 | 1.49% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 5.063825 | 5.132304 | 0.9867 | 1.35% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_3, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000148 | 0.000150 | 0.9867 | 1.35% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.038408 | 0.038919 | 0.9869 | 1.33% |
