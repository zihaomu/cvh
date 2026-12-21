# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/256c6f0_to_3e5687b_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-evidence/internal/256c6f0_to_3e5687b_stable_headers/imgproc_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `2 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `2 / 204`
- Geomean speedup: `1.1533`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | opencv_ui | avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | opencv_ui | avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | opencv_ui | avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_0, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | public_header_scalar | avx2 |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_1, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | public_header_scalar | avx2 |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_2, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | public_header_scalar | avx2 |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | public_header_scalar | avx2 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000005 | 0.000006 | 0.8333 | 20.00% |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.130533 | 0.142661 | 0.9150 | 9.29% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.031996 | 0.033813 | 0.9463 | 5.68% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.132703 | 0.139930 | 0.9484 | 5.45% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.180585 | 0.189533 | 0.9528 | 4.96% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.615136 | 0.637043 | 0.9656 | 3.56% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.413592 | 0.427009 | 0.9686 | 3.24% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.311764 | 0.321660 | 0.9692 | 3.17% |
| suite=imgproc, op=MOMENTS, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.002662 | 0.002745 | 0.9698 | 3.12% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.645250 | 2.709990 | 0.9761 | 2.45% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.193029 | 0.197165 | 0.9790 | 2.14% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.175693 | 0.179148 | 0.9807 | 1.97% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 6.740803 | 6.870068 | 0.9812 | 1.92% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.042276 | 0.043084 | 0.9812 | 1.91% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.450968 | 0.459175 | 0.9821 | 1.82% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 16.515976 | 16.779521 | 0.9843 | 1.60% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.264634 | 0.268593 | 0.9853 | 1.50% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015638 | 0.015840 | 0.9872 | 1.29% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 7.410697 | 7.500165 | 0.9881 | 1.21% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.214864 | 0.217440 | 0.9882 | 1.20% |
