# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-evidence/internal/3e6ab23_to_dd9233a_stable_headers/imgproc_current.csv`
- Revisions: `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d` → `dd9233a476e5d4eb3b17660e31b12efd84058ebf`
- Data: `valid`
- Checksum changes requiring review: `0`
- Gate exit code: `1`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Missing cases: `0`
- Added cases: `0`
- Legacy failures / compared: `4 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `4 / 204`
- Geomean speedup: `1.0527`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |
| suite=imgproc, op=GAUSSIANBLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | gauss5x5_fixedpoint | gauss5x5_fixedpoint_avx2 |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | sliding_wide_sum | squared_box_3x3_ring_s32 |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=IS_CONTOUR_CONVEX, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000005 | 0.000006 | 0.8333 | 20.00% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.276672 | 0.305183 | 0.9066 | 10.30% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.200528 | 0.221077 | 0.9071 | 10.25% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.219674 | 0.238871 | 0.9196 | 8.74% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 18.792291 | 20.198591 | 0.9304 | 7.48% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 42.346639 | 45.450957 | 0.9317 | 7.33% |
| suite=imgproc, op=WARP_AFFINE, variant=AFFINE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 6.256554 | 6.703624 | 0.9333 | 7.15% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.157439 | 0.167027 | 0.9426 | 6.09% |
| suite=imgproc, op=BUILD_PYRAMID, variant=LEVELS3_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.133469 | 0.141123 | 0.9458 | 5.73% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.095535 | 0.100161 | 0.9538 | 4.84% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.048694 | 0.050806 | 0.9584 | 4.34% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.377522 | 0.393567 | 0.9592 | 4.25% |
| suite=imgproc, op=PYR_UP, variant=KERNEL_PRECOMPUTED_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precomputed_workspace | 2.017683 | 2.076866 | 0.9715 | 2.93% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.024957 | 0.025595 | 0.9751 | 2.56% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.018738 | 0.019165 | 0.9777 | 2.28% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.191743 | 0.195651 | 0.9800 | 2.04% |
| suite=imgproc, op=BOXFILTER, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.089487 | 0.091101 | 0.9823 | 1.80% |
| suite=imgproc, op=APPROX_POLY_DP, variant=EPS_1_CLOSED, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.146448 | 0.148918 | 0.9834 | 1.69% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.102996 | 0.104730 | 0.9834 | 1.68% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.164691 | 0.167398 | 0.9838 | 1.64% |
