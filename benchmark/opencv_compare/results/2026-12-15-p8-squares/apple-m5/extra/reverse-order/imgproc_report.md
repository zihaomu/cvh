# Internal Benchmark Regression: imgproc

- Baseline CSV: `imgproc_baseline.csv`
- Current CSV: `imgproc_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `15`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0324`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=BOXFILTER, variant=3x3_NORMALIZED_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.111810 | 0.126423 | 0.8844 | 13.07% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.059608 | 0.066450 | 0.8970 | 11.48% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.019760 | 0.021983 | 0.8989 | 11.25% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.014675 | 0.016210 | 0.9053 | 10.46% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.136165 | 0.150258 | 0.9062 | 10.35% |
| suite=imgproc, op=PYR_UP, variant=PUBLIC_RECREATE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=recreate | 0.355854 | 0.391744 | 0.9084 | 10.09% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.081090 | 0.089063 | 0.9105 | 9.83% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.034052 | 0.037300 | 0.9129 | 9.54% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.121004 | 0.132402 | 0.9139 | 9.42% |
| suite=imgproc, op=CVTCOLOR, variant=YUV2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.144573 | 0.157787 | 0.9163 | 9.14% |
| suite=imgproc, op=MEDIAN_BLUR, variant=5x5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.982569 | 1.072360 | 0.9163 | 9.14% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.038071 | 0.041510 | 0.9172 | 9.03% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.055481 | 0.060219 | 0.9213 | 8.54% |
| suite=imgproc, op=CVTCOLOR, variant=YUV2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.111383 | 0.120875 | 0.9215 | 8.52% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.434950 | 0.471135 | 0.9232 | 8.32% |
| suite=imgproc, op=CVTCOLOR, variant=RGBA2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.020421 | 0.022040 | 0.9265 | 7.93% |
| suite=imgproc, op=CVTCOLOR, variant=RGB2RGBA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.024981 | 0.026948 | 0.9270 | 7.87% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.081431 | 0.087654 | 0.9290 | 7.64% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.120010 | 0.129125 | 0.9294 | 7.60% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGRA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015652 | 0.016654 | 0.9398 | 6.40% |
