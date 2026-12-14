# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 140 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-residual-pipeline/pipeline-1.csv`; `sha256:72c3da3de96bdc2e68e04ef6a2d732be2f3b2e155e024e77e5b071bfff3e2305`
  - `build-p8-residual-pipeline/pipeline-2.csv`; `sha256:f04029d18bd3ee047aced86e48abe7f924298b084a3f43a7fb11042dbbc0122f`
  - `build-p8-residual-pipeline/pipeline-3.csv`; `sha256:54994253281393d3d72bd57fd1b16748fe7208658886ad21ffd7a346d346f43a`

## Source and build identity

- cvh: `bb1364a4573d62f1fce1e03494afd733f15823f2`; dirty=`false`; source state `sha256:631f532612c9b8014cbcb6e4a34d4a9bca9b115c2e22472949a52bea061a4af8`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:83c20358b7e740839eee017dc05fe5b71395e60da6ac146ffa82bc0efcce201e`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-residual-pipeline/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-residual-pipeline/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-residual-pipeline/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.650x, 3.118x, 2.581x | 2.773x | [2.581x, 3.118x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.611x, 2.590x, 2.624x | 2.608x | [2.590x, 2.624x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.756x, 2.954x, 2.755x | 2.820x | [2.755x, 2.954x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.807x, 2.919x, 2.829x | 2.851x | [2.807x, 2.919x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.905x, 0.977x, 0.971x | 0.950x | [0.905x, 0.977x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.917x, 0.959x, 0.956x | 0.944x | [0.917x, 0.959x] | 0/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.551x, 2.467x, 2.460x | 2.493x | [2.460x, 2.551x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.459x, 2.494x, 2.528x | 2.494x | [2.459x, 2.528x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.497x, 7.551x, 7.651x | 7.566x | [7.497x, 7.651x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.331x, 7.387x, 7.517x | 7.411x | [7.331x, 7.517x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.308x, 3.274x, 3.282x | 3.288x | [3.274x, 3.308x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.149x, 3.148x, 3.320x | 3.205x | [3.148x, 3.320x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.779x | 2.735x–2.861x | 4.204x | no | yes | fail |
| streaming | 2.732x | 2.693x–2.766x | 4.132x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- No exact predicate passes every frozen speed, confidence, and stability gate.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
