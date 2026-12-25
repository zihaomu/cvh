# cvh 0.1.0 release notes

**Unreleased.** The [release checklist](p11-release.md) tracks validation
and outstanding performance checks. The version in `VERSION.txt` identifies
the CMake package in development.

## Who can use it

cvh provides OpenCV-style operations for C++17 applications that need image
processing without an OpenCV runtime dependency. The first release targets
123 of 220 inventoried Core and Imgproc operation families. Check the
[coverage table](opencv-core-imgproc-api-coverage.md) for supported types,
overloads and border modes. Bayer demosaicing remains a preview.

## Get started

Follow the [CMake and direct include examples](../README.md#usage) and try
[Mat and ROI](../examples/mat.cpp), [image I/O](../examples/image.cpp)
or [model input](../examples/model_input.cpp). Link `cvh::headers` for
compute. `cvh::highgui` additionally needs platform window libraries.
The [classifier example](p9-model-input.md) needs ONNX Runtime.

The [CI matrix](ci.md#6-platform-coverage) covers Linux with GCC and Clang,
macOS with AppleClang and Windows with MSVC. CMake 3.16 or newer is required
for the project build. CPU optimizations default to on and can be disabled
when configuring cvh.

## Performance and limits

The [full comparison](../benchmark/opencv_compare/results/README.md#current-snapshot)
measured cvh `5313fc2` against OpenCV `d48bf69` with one thread. Across 369
comparable cases per host, the geometric mean of OpenCV time divided by cvh
time was 1.0201× on Apple M5 and 0.8175× on AMD EPYC 9334. cvh was faster
in 127 and 114 cases respectively. Check the per-operation results for
your inputs. The remaining BGR-to-NV12 comparison lacked a reference.

The [Pipeline measurements](pipeline-performance-proof-plan.md) distinguish
temporary storage from latency. On both hosts the fused runs used one
execution group, zero full-frame intermediates and zero workspace bytes.
None of the twelve recipe and cache mode combinations on either host met
all speed, confidence and stability criteria. An application targeting an ARM Linux device should measure on that
device before relying on a speedup.
