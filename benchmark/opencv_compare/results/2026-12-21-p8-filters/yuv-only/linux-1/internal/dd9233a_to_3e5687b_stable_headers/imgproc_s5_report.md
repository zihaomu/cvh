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
- Legacy failures / compared: `3 / 204`
- Legacy exit code: `1`
- Exact failures / timed pairs (diagnostic): `3 / 204`
- Geomean speedup: `1.0161`

The GAUSSIANBLUR matrix cases with historical `3x3_*` keys execute a 5×5 Gaussian kernel. The CSV keys are preserved for comparison.

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.035904 | 0.041890 | 0.8571 | 16.67% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.024372 | 0.028248 | 0.8628 | 15.90% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.028904 | 0.032816 | 0.8808 | 13.53% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.162212 | 0.173162 | 0.9368 | 6.75% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.150405 | 0.156772 | 0.9594 | 4.23% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.049661 | 0.051748 | 0.9597 | 4.20% |
| suite=imgproc, op=CONVEX_HULL, variant=CCW_POINTS, depth=CV_32S, channels=2, layout=vector, shape=4096 points, allocation_mode=reuse | 0.051531 | 0.053101 | 0.9704 | 3.05% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.413607 | 0.424554 | 0.9742 | 2.65% |
| suite=imgproc, op=PYR_UP, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.001841 | 0.001883 | 0.9777 | 2.28% |
| suite=imgproc, op=BLUR, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.100452 | 0.102603 | 0.9790 | 2.14% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.130330 | 0.133017 | 0.9798 | 2.06% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 2.910861 | 2.968174 | 0.9807 | 1.97% |
| suite=imgproc, op=COMPARE_HIST, variant=METHOD_1, depth=CV_32F, channels=1, layout=continuous, shape=256 bins, allocation_mode=reuse | 0.000278 | 0.000283 | 0.9823 | 1.80% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 19.470446 | 19.809640 | 0.9829 | 1.74% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 8.683970 | 8.818112 | 0.9848 | 1.54% |
| suite=imgproc, op=BLUR, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.519512 | 0.527533 | 0.9848 | 1.54% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.256796 | 0.260688 | 0.9851 | 1.52% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 8.679865 | 8.811311 | 0.9851 | 1.51% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.177345 | 0.179942 | 0.9856 | 1.46% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 19.497466 | 19.779530 | 0.9857 | 1.45% |
