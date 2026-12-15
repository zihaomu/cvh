# Internal Benchmark Regression: imgproc

- Baseline CSV: `imgproc_s3_baseline.csv`
- Current CSV: `imgproc_s3_current.csv`
- Compared cases: `204`
- Missing cases: `0`
- Added cases: `0`
- Failures: `23`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.0303`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=FIND_CONTOURS, variant=RETR_LIST_SIMPLE, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.086842 | 0.109740 | 0.7913 | 26.37% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.402460 | 0.491448 | 0.8189 | 22.11% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGRA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015421 | 0.017717 | 0.8704 | 14.89% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2BGRA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.025873 | 0.029679 | 0.8718 | 14.71% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.021231 | 0.024285 | 0.8742 | 14.38% |
| suite=imgproc, op=DILATE, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.089160 | 0.101740 | 0.8764 | 14.11% |
| suite=imgproc, op=CVTCOLOR, variant=RGBA2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.021300 | 0.024260 | 0.8780 | 13.90% |
| suite=imgproc, op=CVTCOLOR, variant=RGB2RGBA_U8, depth=CV_8U, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.025992 | 0.029556 | 0.8794 | 13.71% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2RGB_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.016229 | 0.018379 | 0.8830 | 13.25% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.032962 | 0.037323 | 0.8832 | 13.23% |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_F32, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.056263 | 0.063567 | 0.8851 | 12.98% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.118019 | 0.132904 | 0.8880 | 12.61% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.082485 | 0.092819 | 0.8887 | 12.53% |
| suite=imgproc, op=CVTCOLOR, variant=BGRA2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.038708 | 0.043296 | 0.8940 | 11.85% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=1920x1080, allocation_mode=reuse | 0.205790 | 0.228831 | 0.8993 | 11.20% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C3, depth=CV_32F, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.059206 | 0.065721 | 0.9009 | 11.00% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C4, depth=CV_32F, channels=4, layout=continuous, shape=640x480, allocation_mode=reuse | 0.079456 | 0.087921 | 0.9037 | 10.65% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_F32C1, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.019846 | 0.021865 | 0.9077 | 10.17% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.014844 | 0.016337 | 0.9086 | 10.06% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2YUV_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.125842 | 0.138279 | 0.9101 | 9.88% |
