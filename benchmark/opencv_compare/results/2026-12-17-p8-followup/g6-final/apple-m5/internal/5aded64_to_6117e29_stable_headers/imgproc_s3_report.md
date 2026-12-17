# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-default-timer-evidence/internal/5aded64_to_6117e29_stable_headers/imgproc_s3_baseline.csv`
- Current CSV: `build-p8-default-timer-evidence/internal/5aded64_to_6117e29_stable_headers/imgproc_s3_current.csv`
- Revisions: `5aded649ee81374e32b51fc4bbdd376daa860009` → `6117e2916ea59bb0c3d639b0d9d76be572a752e2`
- Data: `valid`
- Checksum changes requiring review: `10`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `1 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `1 / 204`
- Geomean speedup: `1.0394`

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
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.097673 | 0.108338 | 0.9016 | 10.92% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.241590 | 0.259990 | 0.9292 | 7.62% |
| suite=imgproc, op=DEMOSAICING, variant=BAYER_BG_TO_BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.594931 | 0.637979 | 0.9325 | 7.24% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.365075 | 0.389996 | 0.9361 | 6.83% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.516306 | 0.550737 | 0.9375 | 6.67% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.957883 | 1.021685 | 0.9376 | 6.66% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.186663 | 0.195975 | 0.9525 | 4.99% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.354308 | 0.371298 | 0.9542 | 4.80% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.162277 | 0.169723 | 0.9561 | 4.59% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.411558 | 0.429706 | 0.9578 | 4.41% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.679356 | 1.750098 | 0.9596 | 4.21% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.562269 | 0.585646 | 0.9601 | 4.16% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.056706 | 0.058792 | 0.9645 | 3.68% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.022744 | 0.023483 | 0.9685 | 3.25% |
| suite=imgproc, op=DEMOSAICING, variant=BAYER_BG_TO_BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.479777 | 1.527556 | 0.9687 | 3.23% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.269960 | 0.278252 | 0.9702 | 3.07% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.012040 | 0.012390 | 0.9718 | 2.91% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.292077 | 0.300454 | 0.9721 | 2.87% |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 2.465417 | 2.532960 | 0.9733 | 2.74% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 1.095792 | 1.124483 | 0.9745 | 2.62% |
