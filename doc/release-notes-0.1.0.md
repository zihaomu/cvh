# cvh v0.1 release notes

[Download cvh v0.1 and its SHA-256 checksum](https://github.com/zihaomu/cvh/releases/tag/v0.1).
Use Git tag `v0.1` for FetchContent and
`find_package(cvh 0.1.0 EXACT CONFIG REQUIRED)` for the installed CMake
package. The maintainer accepted the [open timing checks](p11-release.md#p116-publication-decision)
for this first release only. All numerical and timing thresholds remain in force.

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
The [classifier](p9-model-input.md) and [YOLOX detector](yolox.md)
use ONNX Runtime. The core headers require neither OpenCV nor ONNX Runtime.

The [CI matrix](ci.md#6-platform-coverage) covers Linux with GCC and Clang,
macOS with AppleClang and Windows with MSVC. CMake 3.16 or newer is required
for the project build. CPU optimizations default to on and can be disabled
when configuring cvh.

## Performance and limits

The [full comparison](../benchmark/opencv_compare/results/README.md#current-snapshot)
measured cvh `7106b4d` against OpenCV `d48bf69` with one thread. Across 369
comparable cases per host, the geometric mean of OpenCV time divided by cvh
time was 1.0237× on Apple M5 and 0.8197× on AMD EPYC 9334. cvh was faster
in 134 and 109 cases respectively. Check the per-operation results for
your inputs. The remaining BGR-to-NV12 comparison lacked a reference.

The [Pipeline measurements](p11-release.md#v01-measurements) distinguish
temporary storage from latency. On both hosts the fused runs used one
execution group, zero full-frame intermediates and zero workspace bytes.
None of the twelve recipe and cache mode combinations on either host met
all speed, confidence and stability criteria. An application targeting an
ARM Linux device should measure on that device before relying on a speedup.
On EPYC, the three BGR-to-RGB linear resize recipes targeting 640×640
took about 2.0–2.24 times the OpenCV latency with hot inputs.
On the shared M5, 46 of 76 retained Core cases exceeded 5% timing spread.

The [internal comparison with pre-P10](../benchmark/opencv_compare/results/2026-12-29-v01-checks/follow-up.en.md)
found one M5 case and 46 EPYC cases more than 8% slower in all six pairs.
For 1080p U8 C3 `inRange` with matrix bounds, EPYC latency increased
from 4.06 to 5.14 ms. On M5 the 1080p F32 C1 `mixChannels` case increased
from 6.75 to 7.74 ms and exceeded the limit in five of six pairs.

### Migration notes

- Supported operations cover documented combinations of types, layouts
  and border modes. Test the combinations your application uses.
- On the [YOLOX example image](yolox.md#switching-from-opencv), both
  preprocessing paths produced the same three detections. Individual input
  values differed by up to one U8 level and one box edge moved by up to
  four pixels. Validate the model on representative data before switching.
- The [expression measurements](../benchmark/deployment/results/2026-12-29-basic-op/README.md#expression-calls)
  show a repeated EPYC slowdown for F32 `value *= a + b`. The
  [follow-up](p12-adoption.md#pr-38-merge-decision-and-follow-up) records
  the scope of that risk and the address controls.
