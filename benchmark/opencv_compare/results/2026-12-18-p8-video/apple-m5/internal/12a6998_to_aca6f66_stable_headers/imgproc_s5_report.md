# Internal Benchmark Regression: imgproc

- Baseline CSV: `build-p8-video-evidence/internal/12a6998_to_aca6f66_stable_headers/imgproc_s5_baseline.csv`
- Current CSV: `build-p8-video-evidence/internal/12a6998_to_aca6f66_stable_headers/imgproc_s5_current.csv`
- Revisions: `12a6998546959e4f4d104af43ba2d88b75758490` → `aca6f6624a9b8d27f58e367f6657359702945b96`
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
- Geomean speedup: `1.0549`

## Dispatch Changes

| Case | Baseline | Current |
| --- | --- | --- |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | scalar_baseline | neon |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | scalar_baseline | neon |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | fixed_coordinate_block | scalar |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | scalar_baseline | neon |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | scalar_baseline | neon |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1280x720, allocation_mode=reuse | fixed_coordinate_block | scalar |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV12_TO_BGR, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | scalar_baseline | neon |
| suite=imgproc, op=CVTCOLOR_TWO_PLANE, variant=NV21_TO_RGB, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | scalar_baseline | neon |
| suite=imgproc, op=WARP_PERSPECTIVE, variant=PROJECTIVE_LINEAR_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080, allocation_mode=reuse | fixed_coordinate_block | scalar |

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=imgproc, op=CVTCOLOR, variant=GRAY2BGR_U8, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.012092 | 0.030604 | 0.3951 | 153.09% |
| suite=imgproc, op=CVTCOLOR, variant=BGR2GRAY_U8, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.033729 | 0.061044 | 0.5525 | 80.98% |
| suite=imgproc, op=PYR_DOWN, variant=PRECOMPUTE_GAUSSIAN5_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=precompute | 0.000567 | 0.000769 | 0.7373 | 35.63% |
| suite=imgproc, op=ACCUMULATE_WEIGHTED, variant=ALPHA_0.125_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.065058 | 0.070817 | 0.9187 | 8.85% |
| suite=imgproc, op=GET_RECT_SUB_PIX, variant=FULL_FRAME_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.014404 | 0.015546 | 0.9265 | 7.93% |
| suite=imgproc, op=FILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.040448 | 0.043652 | 0.9266 | 7.92% |
| suite=imgproc, op=SOBEL, variant=DX1_K3_U8C1_TO_F32, depth=CV_32F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.111675 | 0.120252 | 0.9287 | 7.68% |
| suite=imgproc, op=SQR_BOX_FILTER, variant=3x3_U8C1_TO_F64, depth=CV_64F, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.308023 | 0.331369 | 0.9295 | 7.58% |
| suite=imgproc, op=INTEGRAL, variant=U8C1_TO_S32, depth=CV_32S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.095500 | 0.102540 | 0.9313 | 7.37% |
| suite=imgproc, op=SCHARR, variant=DX1_U8C1_TO_S16, depth=CV_16S, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.103844 | 0.111196 | 0.9339 | 7.08% |
| suite=imgproc, op=SEPFILTER2D, variant=3x3_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.052890 | 0.056535 | 0.9355 | 6.89% |
| suite=imgproc, op=CONNECTED_COMPONENTS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.060198 | 0.064302 | 0.9362 | 6.82% |
| suite=imgproc, op=LUT, variant=U8C1_TABLE_C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.035756 | 0.038098 | 0.9385 | 6.55% |
| suite=imgproc, op=CONNECTED_COMPONENTS_WITH_STATS, variant=SPARSE_8, depth=CV_8U, channels=1, layout=continuous, shape=320x240, allocation_mode=reuse | 0.168271 | 0.178971 | 0.9402 | 6.36% |
| suite=imgproc, op=THRESHOLD, variant=BINARY_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.015677 | 0.016479 | 0.9513 | 5.12% |
| suite=imgproc, op=CONVERT_MAPS, variant=F32_PAIR_TO_FIXED, depth=CV_16S, channels=2, layout=continuous, shape=1280x720, allocation_mode=reuse | 0.333135 | 0.347087 | 0.9598 | 4.19% |
| suite=imgproc, op=BOXFILTER, variant=3x3_U8C3, depth=CV_8U, channels=3, layout=continuous, shape=640x480, allocation_mode=reuse | 0.128756 | 0.134142 | 0.9598 | 4.18% |
| suite=imgproc, op=ADAPTIVE_THRESHOLD, variant=MEAN_K5_BINARY_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.353762 | 0.367879 | 0.9616 | 3.99% |
| suite=imgproc, op=COPYMAKEBORDER, variant=REPLICATE_2PX_U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.007196 | 0.007483 | 0.9616 | 3.99% |
| suite=imgproc, op=EQUALIZE_HIST, variant=U8C1, depth=CV_8U, channels=1, layout=continuous, shape=640x480, allocation_mode=reuse | 0.091213 | 0.094771 | 0.9625 | 3.90% |
