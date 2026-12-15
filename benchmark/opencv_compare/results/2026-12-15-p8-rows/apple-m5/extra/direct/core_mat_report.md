# Internal Benchmark Regression: core_mat

- Baseline CSV: `core_mat_baseline.csv`
- Current CSV: `core_mat_current.csv`
- Compared cases: `716`
- Missing cases: `0`
- Added cases: `0`
- Failures: `139`
- Schema version: `2`
- Max slowdown gate: `8.00%`
- Geomean speedup: `1.2540`

## Top Regressions

| Case | Baseline ms | Current ms | Speedup | Slowdown |
| --- | --- | --- | --- | --- |
| suite=core_mat, op=DIVIDE, variant=scalar_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.306981 | 0.688004 | 0.4462 | 124.12% |
| suite=core_mat, op=IN_RANGE, variant=scalar_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.213967 | 0.443552 | 0.4824 | 107.30% |
| suite=core_mat, op=ADD, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.302550 | 0.607823 | 0.4978 | 100.90% |
| suite=core_mat, op=MAT_RESHAPE, variant=to_vector_view, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=none | 0.000050 | 0.000100 | 0.5000 | 100.00% |
| suite=core_mat, op=IN_RANGE, variant=mat_bounds, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.292279 | 0.564446 | 0.5178 | 93.12% |
| suite=core_mat, op=BITWISE_AND, variant=mat_mat_raw_bits, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.332490 | 0.640773 | 0.5189 | 92.72% |
| suite=core_mat, op=MULTIPLY, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.309552 | 0.593423 | 0.5216 | 91.70% |
| suite=core_mat, op=EXTRACT_CHANNEL, variant=last_channel, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.023721 | 0.045265 | 0.5240 | 90.82% |
| suite=core_mat, op=MAT_RELEASE_CREATE, variant=release_then_create, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000135 | 0.000248 | 0.5444 | 83.70% |
| suite=core_mat, op=ROTATE, variant=clockwise_90, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 2.013929 | 3.607556 | 0.5583 | 79.13% |
| suite=core_mat, op=MAT_COPYTO, variant=roi_to_continuous, depth=CV_32F, channels=1, layout=roi, shape=1920x1080C1, allocation_mode=reuse | 0.130719 | 0.233385 | 0.5601 | 78.54% |
| suite=core_mat, op=DIVIDE, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.306721 | 0.546592 | 0.5612 | 78.20% |
| suite=core_mat, op=MULTIPLY, variant=mat_scalar, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.307127 | 0.546502 | 0.5620 | 77.94% |
| suite=core_mat, op=SUBTRACT, variant=scalar_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.307971 | 0.546915 | 0.5631 | 77.59% |
| suite=core_mat, op=FLIP, variant=horizontal, depth=CV_8U, channels=3, layout=continuous, shape=640x480C3, allocation_mode=reuse | 0.025683 | 0.045390 | 0.5658 | 76.73% |
| suite=core_mat, op=BITWISE_XOR, variant=mat_scalar_masked, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.348813 | 0.616408 | 0.5659 | 76.72% |
| suite=core_mat, op=MAT_CLONE, variant=full_copy, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=recreate | 0.122258 | 0.211452 | 0.5782 | 72.96% |
| suite=core_mat, op=TRANSPOSE, variant=last_two, depth=CV_8U, channels=3, layout=continuous, shape=1920x1080C3, allocation_mode=reuse | 1.931004 | 3.315998 | 0.5823 | 71.72% |
| suite=core_mat, op=MIN, variant=mat_mat, depth=CV_32F, channels=1, layout=continuous, shape=1920x1080C1, allocation_mode=reuse | 0.246575 | 0.416188 | 0.5925 | 68.79% |
| suite=core_mat, op=MAT_CREATE, variant=alternate_shape, depth=CV_32F, channels=1, layout=none, shape=1920x1080C1, allocation_mode=recreate | 0.000137 | 0.000231 | 0.5931 | 68.61% |
