# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/5aded64_to_8b100a2_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_8b100a2_stable_headers/imgproc_s2_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `8b100a290d6f50a32e35d359cf3a8464d433e813`
- Data: `valid`
- Checksum changes requiring review: `10`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `6 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `6 / 204`
- Geomean speedup: `1.0790`

## Checksum Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 11892399343957913142 | 18149611019876213314 |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 1905381309636228138 | 6949304227280471696 |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 8566012320161176946 | 3502763740437395283 |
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
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.002323 | 0.004003 | 0.5803 | 72.32% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.042110 | 0.071392 | 0.5898 | 69.54% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.043353 | 2.347377 | 0.8705 | 14.88% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.015089 | 0.016676 | 0.9048 | 10.52% |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 3.529775 | 3.880311 | 0.9097 | 9.93% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.036466 | 0.039717 | 0.9181 | 8.92% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.021491 | 0.022644 | 0.9491 | 5.37% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.241652 | 0.250862 | 0.9633 | 3.81% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.243606 | 0.252210 | 0.9659 | 3.53% |
| suite=imgproc, op=CVTCOLOR, variant=RGBA2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.244113 | 0.251458 | 0.9708 | 3.01% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.255120 | 0.262528 | 0.9718 | 2.90% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2BGRA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.301939 | 0.310628 | 0.9720 | 2.88% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.136657 | 0.140364 | 0.9736 | 2.71% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.103042 | 0.105699 | 0.9749 | 2.58% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.128384 | 0.131413 | 0.9770 | 2.36% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.506043 | 0.517520 | 0.9778 | 2.27% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 5.953489 | 6.087093 | 0.9781 | 2.24% |
| suite=imgproc, op=CVTCOLOR, variant=YUV2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.197997 | 0.202382 | 0.9783 | 2.21% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.290209 | 0.295942 | 0.9806 | 1.98% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.045088 | 0.045974 | 0.9807 | 1.97% |
