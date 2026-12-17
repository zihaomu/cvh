# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-followup-evidence/internal/5aded64_to_c221798_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-p8-followup-evidence/internal/5aded64_to_c221798_stable_headers/imgproc_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `c2217983b3d0bb724c6e6e0c0d68adae7287ce6e`
- Data: `invalid`
- Checksum changes requiring review: `10`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `32 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `32 / 203`
- Geomean speedup: `1.0373`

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
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040556 | 0.069617 | 0.5826 | 71.66% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.045062 | 0.058792 | 0.7665 | 30.47% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.596562 | 0.753171 | 0.7921 | 26.25% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.581765 | 1.943131 | 0.8140 | 22.85% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_2, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.376760 | 1.672462 | 0.8232 | 21.48% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_0, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.522735 | 1.773573 | 0.8586 | 16.47% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_1, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.589138 | 1.819067 | 0.8736 | 14.47% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000156 | 0.000177 | 0.8814 | 13.46% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.097148 | 1.241398 | 0.8838 | 13.15% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.085110 | 0.095585 | 0.8904 | 12.31% |
| suite=imgproc, op=FILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.060508 | 0.067525 | 0.8961 | 11.60% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.109356 | 0.121790 | 0.8979 | 11.37% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.092183 | 0.102110 | 0.9028 | 10.77% |
| suite=imgproc, op=BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.123271 | 0.136277 | 0.9046 | 10.55% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.123092 | 0.135956 | 0.9054 | 10.45% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.032883 | 0.036265 | 0.9067 | 10.28% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.183848 | 0.202748 | 0.9068 | 10.28% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.101542 | 0.111969 | 0.9069 | 10.27% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.015308 | 0.016879 | 0.9069 | 10.26% |
| suite=imgproc, op=BLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.133292 | 0.146888 | 0.9074 | 10.20% |
