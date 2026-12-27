# Detect objects in an image with YOLOX-Nano

This optional C++17 example reads an image with cvh, fills an ONNX
Runtime CPU tensor, decodes the raw detector output and saves a PNG with
bounding boxes. The CLI prints the zero-based [COCO class IDs](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/data/datasets/coco_classes.py),
confidence and pixel coordinates. Only the example links the inference
runtime. The default cvh package does not download or link any model,
ONNX Runtime or OpenCV.

## Run from a checkout

Use macOS or Linux with CMake 3.16+, a C++17 compiler and a CPU archive
from [ONNX Runtime 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0).
Set `ORT_ROOT` to its extracted directory containing `include/` and `lib/`.
For example, on Apple Silicon run the following from the cvh checkout.

```sh
set -e
mkdir -p build-edge-runtime
curl -fL --retry 3 -o build-edge-runtime/ort.tgz \
  https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-osx-arm64-1.32.0.tgz
echo '8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043  build-edge-runtime/ort.tgz' | shasum -a 256 -c -
tar xzf build-edge-runtime/ort.tgz -C build-edge-runtime
export ORT_ROOT="$PWD/build-edge-runtime/onnxruntime-osx-arm64-1.32.0"
```

Use the [official 416×416 ONNX export](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/demo/ONNXRuntime/README.md).
The following commands keep the model, fixture and results in the build tree.

```sh
set -e
mkdir -p build-edge-runtime
(
  cd build-edge-runtime
  curl -fL --retry 3 -o yolox_nano.onnx \
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
  curl -fL --retry 3 -o dog.jpg \
    https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/6ddff4824372906469a7fae2dc3206c7aa4bbaee/assets/dog.jpg
  echo 'c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d  yolox_nano.onnx' | shasum -a 256 -c -
  echo '5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866  dog.jpg' | shasum -a 256 -c -
)
cmake -S examples -B build-detector -DCMAKE_BUILD_TYPE=Release \
  -DCVH_SOURCE="$PWD" -DCVH_ONNXRUNTIME_ROOT="${ORT_ROOT:?Set ORT_ROOT first}"
cmake --build build-detector --target onnx_yolox --parallel 2
build-detector/onnx_yolox build-edge-runtime/yolox_nano.onnx \
  build-edge-runtime/dog.jpg build-edge-runtime/detections.png --verify
```

Open `build-edge-runtime/detections.png`. For a different photo, replace
`dog.jpg` and choose a separate output PNG. A successful run can return
zero detections. The output file will be replaced if it already exists.
Use trusted model files and review upstream terms before redistributing
any weights or example images.

## What to check

| Detection on Apple M5 | Score | Left, top, right, bottom |
| --- | ---: | --- |
| Dog (16) | 0.856 | 132, 206, 327, 544 |
| Bicycle (1) | 0.801 | 59, 137, 573, 424 |
| Car (2) | 0.797 | 466, 78, 693, 172 |

Linux x86-64 (EPYC 9334) and the [Linux ARM64 runner](https://github.com/zihaomu/cvh/actions/runs/52116409826)
returned the same three boxes. Scores agreed to the precision shown.

The [example](../examples/onnx_yolox.cpp) follows the [YOLOX input convention](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/data/data_augment.py).
It preserves aspect ratio, uses bilinear U8 resize and places the image
at the top left, padding the bottom and right with 114. Values remain
in BGR order at 0–255 in a float32 NCHW tensor. A centered letterbox
or division by 255 would change this model's input.

The raw float32 head must be `[1,3549,85]`. The example reconstructs boxes
from grid strides 8, 16 and 32 and retains objectness times the best
class score at or above 0.30. It maps to original pixels, clips to image
bounds, then applies class-agnostic suppression at IoU above 0.45.
Printed right and bottom bounds are exclusive. The example targets this
specific export. Other YOLO families may encode boxes and scores differently.

`--verify` compares all 519,168 input values with a staged border and split
after the common resize. This checks tensor packing, not the resize itself
or agreement with another decoder. The [Linux ARM64 check](../.github/workflows/onnx-arm64.yml)
runs with optimization on and off, checks three classes and positions
and compares the two PNGs on that host. One image cannot establish
dataset accuracy or edge-device speed.

## Switching from OpenCV

We ran the same model twice per host, changing only how the tensor was
prepared. On the pinned photo, **both paths found the dog, bicycle and car**.
One edge of one box moved on each host. The other eleven coordinates matched.

| Host | Different values out of 519,168 | Box edge | OpenCV → cvh | Score for that object |
| --- | ---: | --- | ---: | ---: |
| Apple M5 | 63,403 | Dog, right | 326 → 327 | 0.855341 → 0.855511 |
| EPYC 9334 | 46,805 | Bicycle, left | 55 → 59 | 0.800102 → 0.801380 |

Every input difference was exactly one U8 level. The cvh tensors on the
two hosts differed at four positions. The OpenCV tensors differed at
83,568. All four inputs used the same decoded BGR bytes. Test your own
validation set, especially detections near the score and overlap thresholds.

To reproduce the comparison, use the [static OpenCV builds](../benchmark/deployment/results/2026-12-27/README.md#inputs-and-raw-results)
and ONNX Runtime 1.32.0. Decode once with cvh. The SHA-256 of the packed
768×576 BGR bytes is `80b1ead4a9bf9d8063c175f441e168b9300c0f8369cd6277dc81dde57e971563`.
Compare `prepare` with a single-threaded reference using `cv::resize`
to 416×312 with `INTER_LINEAR`, `cv::copyMakeBorder` with 104 rows of
(114, 114, 114) below the image, and `cv::split` into BGR planes cast to
float32. Compare all elements and run both tensors through the same
session and box decoder. This separate check leaves the example free of
an OpenCV dependency.
