# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-evidence/internal/5aded64_to_4d65a69_stable_headers/imgproc_baseline.csv`
- Current CSV: `build-evidence/internal/5aded64_to_4d65a69_stable_headers/imgproc_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `6`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `0.9952`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.75_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 1.243897 | 1.641823 | 0.7576 | 31.99% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.147083 | 0.192502 | 0.7641 | 30.88% |
| suite=imgproc, op=PYR_DOWN, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.001140 | 0.001401 | 0.8137 | 22.89% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.288525 | 0.336285 | 0.8580 | 16.55% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.397109 | 0.452337 | 0.8779 | 13.91% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_0.75_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.353927 | 0.398602 | 0.8879 | 12.62% |
| suite=imgproc, op=PYR_UP, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.011186 | 0.012052 | 0.9281 | 7.74% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.370235 | 0.398475 | 0.9291 | 7.63% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.622441 | 2.781764 | 0.9427 | 6.08% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.767516 | 0.810830 | 0.9466 | 5.64% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.589216 | 0.620477 | 0.9496 | 5.31% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040062 | 0.042145 | 0.9506 | 5.20% |
| suite=imgproc, op=PYR_DOWN, variant=PUBLIC_RECREATE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=recreate | 0.040037 | 0.042030 | 0.9526 | 4.98% |
| suite=imgproc, op=RESIZE, variant=INTER_NEAREST_EXACT_0.75_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.276712 | 0.290030 | 0.9541 | 4.81% |
| suite=imgproc, op=LAPLACIAN, variant=K3_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 10.039047 | 10.519047 | 0.9544 | 4.78% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 10.036608 | 10.494162 | 0.9564 | 4.56% |
| suite=imgproc, op=GAUSSIANBLUR, variant=3x3_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.458518 | 0.479244 | 0.9568 | 4.52% |
| suite=imgproc, op=CANNY, variant=A3_L1_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 44.463621 | 45.710883 | 0.9727 | 2.81% |
| suite=imgproc, op=PYR_UP, variant=GAUSSIAN5_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 2.833137 | 2.907988 | 0.9743 | 2.64% |
| suite=imgproc, op=PYR_DOWN, variant=GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.101776 | 0.104164 | 0.9771 | 2.35% |
