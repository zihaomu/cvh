# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-allocation-evidence/internal/5aded64_to_57a4df8_stable_headers/imgproc_s2_baseline.csv`
- Current CSV: `build-p8-allocation-evidence/internal/5aded64_to_57a4df8_stable_headers/imgproc_s2_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `2`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0573`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.004944 | 0.005477 | 0.9027 | 10.78% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.082548 | 0.089185 | 0.9256 | 8.04% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.031310 | 0.033733 | 0.9282 | 7.74% |
| suite=imgproc, op=RESIZE, variant=INTER_LINEAR_0.5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.004877 | 0.005250 | 0.9290 | 7.65% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.014717 | 0.015804 | 0.9312 | 7.39% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.011463 | 0.012294 | 0.9324 | 7.25% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.246823 | 0.264229 | 0.9341 | 7.05% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.034613 | 0.036777 | 0.9412 | 6.25% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_1, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.495952 | 1.587375 | 0.9424 | 6.11% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_0, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.434015 | 1.519813 | 0.9435 | 5.98% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_2, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.298248 | 1.375846 | 0.9436 | 5.98% |
| suite=imgproc, op=MATCH_TEMPLATE, variant=METHOD_3, depth=CV_8U, channels=1, layout=continuous, shape=320x240/16x16, allocation_mode=reuse | 1.493817 | 1.570527 | 0.9512 | 5.14% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.020119 | 0.021135 | 0.9519 | 5.05% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.057831 | 0.060658 | 0.9534 | 4.89% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.435790 | 0.456808 | 0.9540 | 4.82% |
| suite=imgproc, op=STACK_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.093840 | 0.098106 | 0.9565 | 4.55% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.061360 | 0.064117 | 0.9570 | 4.49% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.016096 | 0.016760 | 0.9604 | 4.13% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040058 | 0.041700 | 0.9606 | 4.10% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGRA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.016012 | 0.016665 | 0.9608 | 4.08% |
