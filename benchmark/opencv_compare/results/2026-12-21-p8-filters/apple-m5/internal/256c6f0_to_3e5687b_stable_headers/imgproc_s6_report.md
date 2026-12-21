# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-input-paired-evidence/internal/256c6f0_to_3e5687b_stable_headers/imgproc_s6_baseline.csv`
- Current CSV: `build-p8-input-paired-evidence/internal/256c6f0_to_3e5687b_stable_headers/imgproc_s6_current.csv`
- Revisions: `256c6f038302d424705adbb6770e4c8c30dc849e` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `31 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `31 / 204`
- Geomean speedup: `1.0407`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.035092 | 0.075533 | 0.4646 | 115.24% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.220621 | 0.330254 | 0.6680 | 49.69% |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 1.910425 | 2.381721 | 0.8021 | 24.67% |
| suite=imgproc, op=BILATERAL_FILTER, variant=D5_SIGMA35_2_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 12.887592 | 16.028910 | 0.8040 | 24.37% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.133298 | 0.156896 | 0.8496 | 17.70% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.093506 | 0.109863 | 0.8511 | 17.49% |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.373248 | 0.438148 | 0.8519 | 17.39% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.094306 | 0.110700 | 0.8519 | 17.38% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.227096 | 0.266106 | 0.8534 | 17.18% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.039740 | 0.046488 | 0.8548 | 16.98% |
| suite=imgproc, op=ERODE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.039729 | 0.046456 | 0.8552 | 16.93% |
| suite=imgproc, op=MORPHOLOGYEX, variant=GRADIENT_3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.184869 | 0.216140 | 0.8553 | 16.92% |
| suite=imgproc, op=MEDIAN_BLUR, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.272994 | 0.313196 | 0.8716 | 14.73% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.044262 | 0.050242 | 0.8810 | 13.51% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.067281 | 0.075854 | 0.8870 | 12.74% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.132598 | 0.148762 | 0.8913 | 12.19% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.087319 | 0.097640 | 0.8943 | 11.82% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.060808 | 0.067617 | 0.8993 | 11.20% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.037525 | 0.041712 | 0.8996 | 11.16% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.102702 | 0.113971 | 0.9011 | 10.97% |
