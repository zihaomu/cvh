# P9 on-device inference

Start at `e82ffe2` with one image classifier from the
[P9 application candidates](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-v0.1-p8-correctness-and-release-plan.md#6-p9-候选方向).
Keep inference optional and outside the installed cvh headers.

| Stage | Status | Acceptance |
| --- | --- | --- |
| P9.1 Image to CPU tensor | Implemented | Compare the full input tensor, all scores and the winning class. See the M5 results below and [Linux ARM64 runs](https://github.com/zihaomu/cvh/actions/workflows/onnx-arm64.yml). |
| P9.2 Camera frames | Implemented | [Replay a video frame](#replay-a-video-frame) as NV12 and NV21. Check color range, independent plane strides, model input and all scores against a staged reference. |
| P9.3 Device measurements | Planned | On a named Linux edge device, measure preprocessing, inference, frame latency and peak memory separately. Record the model, capture, CPU settings and variance. |

Use the first two stages to select any further optimization work. Hosted ARM64
checks cover compatibility. Device performance and dataset accuracy require
separate measurements. The P8 release gates remain open.

## Run SqueezeNet on one image

The [classifier](../examples/onnx_classifier.cpp) uses the CPU package from
[ONNX Runtime 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0).
Extract the archive for your platform, for example `onnxruntime-osx-arm64-1.32.0.tgz`
or `onnxruntime-linux-aarch64-1.32.0.tgz`. Set `ORT_ROOT` to the extracted
directory containing `include` and `lib`. Run these commands in the cvh checkout.

```sh
mkdir -p build-edge-runtime
model=build-edge-runtime/squeezenet1.1-7.onnx
curl -fsSL --retry 3 -o "$model" https://media.githubusercontent.com/media/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
echo "1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088  $model" | shasum -a 256 -c -
cmake -S examples -B build-consumer-onnx-arm64-release -DCMAKE_BUILD_TYPE=Release \
  -DCVH_SOURCE="$PWD" -DCVH_ONNXRUNTIME_ROOT="${ORT_ROOT:?Set ORT_ROOT to the extracted CPU package}"
cmake --build build-consumer-onnx-arm64-release --target onnx_classifier --parallel 2
build-consumer-onnx-arm64-release/onnx_classifier "$model" \
  test/imgproc/data/opencv_extra/cv/shared/fruits.png --verify
```

The model and runtime stay outside the repository. Leaving `CVH_ONNXRUNTIME_ROOT`
empty keeps the existing example targets and their dependencies unchanged.
For a single prediction, supply your own image and omit `--verify`.

## Contract and checks

The recipe decodes BGR bytes, swaps to RGB, applies bilinear resize directly
to 224×224 and writes one contiguous float32 NCHW tensor. It uses
[SqueezeNet's ImageNet normalization](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/squeezenet/README.md)
in byte units. The ONNX Runtime value owns the input allocation and outlives
its borrowed cvh view. The CPU session uses one intra-op thread.

`--verify` also resizes before swapping channels to exercise the staged
implementation. It compares all 150,528 float inputs and all 1,000 finite
scores bit for bit within the same session. The
[ARM64 check](../.github/workflows/onnx-arm64.yml) runs with optimization
on and off and requires the pinned fixture to predict zero-based class
[951, lemon](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt#L952).
The top score is a raw model output.

On 2026-12-22, Apple M5 Release with AppleClang 21 reported NEON with
optimization on and scalar with it off. Both runs passed both comparisons
and returned class 951 with a displayed score of 31.8876. The fused plan
reported zero workspace bytes in both runs. The model, image, input tensor,
prepared tables and runtime allocations are outside this count.

## Replay a video frame

Use the same model and executable as above. This example reads one recorded
frame from a file. It does not open a camera. The
[Chromium fixture metadata](https://github.com/chromium/chromium/blob/ee69c5cc8f1b04eafe4b1a6e3c5a77b15b078df4/media/test/data/bear_320x192.nv12.yuv.json)
specifies NV12 at 320×192. The matrix, chroma location and range are absent
from the metadata. For replay we choose BT.601 with centered chroma and
exercise both ranges explicitly.

```sh
frame=build-edge-runtime/bear_320x192.nv12.yuv
curl -fsSL --retry 3 -o "$frame" https://raw.githubusercontent.com/chromium/chromium/ee69c5cc8f1b04eafe4b1a6e3c5a77b15b078df4/media/test/data/bear_320x192.nv12.yuv
echo "dfba671f42eacfa1ee78202d9f40458f401335bc7260dfb5789b756844974e62  $frame" | shasum -a 256 -c -
build-consumer-onnx-arm64-release/onnx_classifier "$model" "$frame" \
  --nv12 320 192 320 320 limited --verify
```

After the format flag, pass width, height, Y stride, chroma stride and
`limited` or `full`. Both dimensions must be positive and even. Each stride
is in bytes and must be at least the width. The file contains exactly
`height × Y stride` bytes followed by `height / 2 × chroma stride` bytes,
including final-row padding. NV12 stores UV pairs and `--nv21` expects VU.
For live buffers, use `cvh::nv12` or `cvh::nv21` with the two plane addresses,
capacities, strides and the capture's actual color specification. Keep the
buffers alive until the plan finishes.

The normal path writes directly into the ONNX Runtime tensor. Only
`--verify` materializes a full-resolution BGR image via the U8 identity
recipe before the staged image path. Both paths share YUV color arithmetic.
The independent formula checks live in `PipelineYuvTest`. The
[replay check](../scripts/check_onnx_camera.py) compares input and score
checksums across UV orders, tight rows, padded rows with 337/351-byte
strides and optimization modes on the same host. It also checks black at
Y=16 limited and Y=0 full with neutral chroma, plus malformed inputs.

On 2026-12-23 the Apple M5 Release run matched all 150,528 inputs and
1,000 scores bitwise against the staged path in all 16 replay combinations.
Both modes reported `yuv420-f32-scalar` and zero plan workspace bytes.
The predicted class was 289 in both ranges, with raw top scores of 16.2654
for limited and 15.9017 for full. These are consistency checks on a single
frame. They do not establish the correct capture range or model accuracy.

### P9.2 Boundary checks

Review found a chroma read past the plane when a float rounded the last
sample index 16,777,219 up to 16,777,220. The sampler now clamps exact
quarter-sample coordinates before converting the fractional part to float.
The staged resize uses pointer-sized channel offsets for wide BGR rows.
`PipelineYuvTest` checks the extreme coordinates without allocating a giant
frame, alongside the existing independent color and stride tests.
