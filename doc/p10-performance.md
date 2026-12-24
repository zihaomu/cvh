# P10 operator performance

Starting library revision `0802c8c`. Compare the same C++17 Release
configuration on Apple M5 and Linux AMD EPYC 9334 with pinned upstream
OpenCV `d48bf69`. These measurements are separate from the hosted Xeon
snapshot. Keep machine paths and SSH credentials out of the source tree.

| Batch | Target cases in the full comparison | Required reduction in cvh latency | State |
| --- | --- | --- | --- |
| P10.1 | blendLinear U8 C3 with F32 weights | 25% on each host | Measured, pending review and CI |
| P10.2 | Linux U8 BGR to RGB, BGRA and interleaved YUV | 40% per case | In progress |
| P10.3 | Linux U8 C3 linear resize at 0.75, continuous and ROI | 30% per case | Planned |
| P10.4 | F32 bilinear translation with replicate border, C1/C3/C4 | 20% per case on each host | Planned |
| P10.5 | Linux U8 C1 boxFilter 3×3 at 1080p and adaptiveThreshold mean 11×11 | 25% per case | Planned |

## Measurement and acceptance

Use the existing OpenCV comparison binary with `--profile full --impl cvh_auto
--threads 1 --warmup 2 --iters 10 --repeats 5` and its existing per-case
overrides. Keep baseline and candidate executables. Alternate AB, BA, AB on
the same host and CPU policy. For each row compute 100 × (1 − median of the
three paired candidate / baseline cvh times). Check each pair for direction
and repeat noisy or contradictory results. Do not average away a missed case.
OpenCV times provide context. A speedup relative to cvh is a separate metric.

Keep the original tolerances, checksums, forced dispatch and fallback behavior.
Run targeted tests, the affected module, upstream comparisons and CI. Keep
the code small, record rejected experiments and remove unsuccessful kernels.
The independent review and CI apply before merging each batch.

The tables give three paired cvh times in milliseconds in pair order.
OpenCV is the median across the three candidate runs. All runs retain 369
OK rows and one unsupported BGR-to-NV12 encoder (no single-call upstream
reference). A dispatch label of `opencv_ui` records the universal intrinsics
route. The runner reports the ISA as unknown on that route. Linux runs
pin one thread to logical CPU 24 with GCC 13.3. Apple runs use the OS scheduler
and Apple Clang. Both use the default Release target without a native ISA flag.

## P10.1 — blendLinear

The U8 C3 loop now shares weight loads and reciprocals across the channels
of 16 pixels. The first M5 probe (~0.19 ms) lacked protection for signed
weights and very large intermediates. The accepted path returns to the
scalar loop for the remainder of a row when a block has unsafe weights.
Tests cover odd widths, padded ROIs, in-place use with both normal and
negative weights, and dispatch controls. The internal imgproc benchmark
also reports the observed dispatch and kernel route after review.
The imgproc suite and OpenCV contract smoke test passed on both machines.

| Host | Baseline ms | Candidate ms | Reduction | OpenCV ms | Dispatch / observed ISA |
| --- | --- | --- | --- | --- | --- |
| m5 | 0.518621, 0.493004, 0.597100 | 0.237267, 0.236512, 0.245279 | 54.3% | 0.220754 | opencv_ui/unknown |
| x86 | 2.792053, 2.790545, 2.788877 | 0.552229, 0.553675, 0.552879 | 80.2% | 0.856630 | opencv_ui/unknown |
