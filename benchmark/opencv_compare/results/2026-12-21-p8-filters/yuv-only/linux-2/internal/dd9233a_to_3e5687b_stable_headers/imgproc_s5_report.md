# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/imgproc_s5_baseline.csv`
- Current CSV: `build-evidence/internal/dd9233a_to_3e5687b_stable_headers/imgproc_s5_current.csv`
- Revisions: `dd9233a476e5d4eb3b17660e31b12efd84058ebf` → `3e5687bde264b23e628d3f7d2a6f338c2147387b`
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
- Geomean speedup: `1.0246`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.274621 | 0.300630 | 0.9135 | 9.47% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_U8C4, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.276608 | 0.302530 | 0.9143 | 9.37% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 1.065882 | 1.149197 | 0.9275 | 7.82% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.371022 | 0.397353 | 0.9337 | 7.10% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.023207 | 0.024817 | 0.9351 | 6.94% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.641988 | 2.788119 | 0.9476 | 5.53% |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 1.934271 | 2.017620 | 0.9587 | 4.31% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 6.250046 | 6.514673 | 0.9594 | 4.23% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.283638 | 2.374356 | 0.9618 | 3.97% |
| suite=imgproc, op=REMAP, variant=FLOAT_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | 13.679084 | 14.193508 | 0.9638 | 3.76% |
| suite=imgproc, op=BLEND_LINEAR, variant=U8C3_F32_WEIGHTS, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.969448 | 3.078717 | 0.9645 | 3.68% |
| suite=imgproc, op=CALC_HIST, variant=U8C1_256, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.048584 | 0.050355 | 0.9648 | 3.65% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.005535 | 0.005660 | 0.9779 | 2.26% |
| suite=imgproc, op=FILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.094375 | 0.095924 | 0.9839 | 1.64% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 8.503351 | 8.638457 | 0.9844 | 1.59% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.024969 | 0.025363 | 0.9845 | 1.58% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.191003 | 0.193869 | 0.9852 | 1.50% |
| suite=imgproc, op=BOUNDING_RECT, variant=S32_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.000447 | 0.000453 | 0.9868 | 1.34% |
| suite=imgproc, op=CONVERT_MAPS, variant=F32_PAIR_TO_FIXED, depth=CV_16S, channels=2, layout=continuous, shape=640x480, allocation_mode=reuse | 0.208270 | 0.210775 | 0.9881 | 1.20% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.018396 | 0.018617 | 0.9881 | 1.20% |
