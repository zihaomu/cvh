# Cost of a C++17 consumer

Use existing Release builds of the same OpenCV revision, with core and
imgproc built as static archives and shared libraries respectively. Pass
their CMake build directories. Run from the cvh checkout with Python 3.9+
and CMake 3.16+ on macOS or Linux.

```sh
python3 benchmark/deployment/measure.py --static ../opencv/build-slim \
  --shared ../opencv/build-cpu-only --build build-deployment-release \
  --out build-deployment-release/results
```

Reuse the build directory with the same toolchain and packages. Choose
a fresh output path. Each program has two translation units and processes
the same generated 1920×1080 BGR frame on one thread. Crop clones a
non-contiguous ROI. Preprocess resizes to 224×224, swaps to RGB, and
writes planar float32 divided by 255. These are ordinary public API calls.
The shared packing loop is identical. All six executions must succeed.
Each complete output has its own SHA-256 digest. We record byte equality,
the number of differing values and the largest difference from cvh.
The crop must be exact. Preprocessing requires exact normalized U8 values
and uses the existing [U8 linear resize limit](../../test/opencv_contract/opencv_contract_backend.cpp)
of one level before division by 255. A passing resize can change a tensor.
Check model results separately before migrating.

Each `bin/<app>` directory is a standalone runtime payload. Size counts
file lengths, with no compression, post-link stripping or LTO added.
The executable uses a relative search path. We inspect linked dependencies
with otool or ldd and include each required OpenCV shared object once.
OS libraries are listed separately. We exclude debug companions, headers,
toolchains, the model and inference runtime. These figures apply to a new
deployment. If OpenCV already ships with the host application, consider
the executable column separately. Different applications may use more
modules, and their costs will differ.
