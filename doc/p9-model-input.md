# P9 on-device inference

Start at `e82ffe2` with one image classifier from the
[P9 application candidates](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-v0.1-p8-correctness-and-release-plan.md#6-p9-候选方向).
Keep inference optional and outside the installed cvh headers.

| Stage | Status | Acceptance |
| --- | --- | --- |
| P9.1 Image to CPU tensor | Implemented | Compare the full input tensor, all scores and the winning class. See the M5 results below and [Linux ARM64 runs](https://github.com/zihaomu/cvh/actions/workflows/onnx-arm64.yml). |
| P9.2 Camera frames | In progress | Replay a documented capture as NV12 and NV21. Check the color range, independent plane strides, model input and all scores against a staged reference. |
| P9.3 Device measurements | Planned | On a named Linux edge device, measure preprocessing, inference, frame latency and peak memory separately. Record the model, capture, CPU settings and variance. |

Use the first two stages to select any further optimization work. Hosted ARM64
checks cover compatibility. Device performance and dataset accuracy require
separate measurements. The P8 release gates remain open.

### P9.2 Boundary checks

Review found a chroma read past the plane when a float rounded the last
sample index 16,777,219 up to 16,777,220. The sampler now clamps exact
quarter-sample coordinates before converting the fractional part to float.
The staged resize uses pointer-sized channel offsets for wide BGR rows.
`PipelineYuvTest` checks the extreme coordinates without allocating a giant
frame, alongside the existing independent color and stride tests.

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
