# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 74 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-allocation-pipeline/pipeline-1.csv`; `sha256:b346fc79074e3ec5fa291f1b1d1d491efefbcc17a9dea69e7a7ea76fb1da50db`
  - `build-p8-allocation-pipeline/pipeline-2.csv`; `sha256:693c60b8272fe3ba032c254707ea44a40a723287be1aadb08273cbf19ada986b`
  - `build-p8-allocation-pipeline/pipeline-3.csv`; `sha256:3fe694963595150d26c392adbd3d704fc57dedd19fe74b756318e4f2d6358590`

## Source and build identity

- cvh: `57a4df82078923d44a6730ca8872ab93eaf634d1`; dirty=`false`; source state `sha256:a71120f9fc0c80a79b7f077592dd8653436cc1a6cb895c4da70df49355d4df56`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:1f2ab88f1e542b078ddc1428fbfc1757b2689397feff092043d4f1863dea9a54`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-allocation-pipeline/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-allocation-pipeline/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-allocation-pipeline/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.555x, 2.526x, 2.497x | 2.526x | [2.497x, 2.555x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.568x, 2.551x, 2.657x | 2.592x | [2.551x, 2.657x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.733x, 2.713x, 2.721x | 2.722x | [2.713x, 2.733x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.787x, 2.825x, 2.779x | 2.797x | [2.779x, 2.825x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.963x, 0.965x, 0.976x | 0.968x | [0.963x, 0.976x] | 0/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.951x, 0.958x, 0.952x | 0.954x | [0.951x, 0.958x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.404x, 2.464x, 2.414x | 2.427x | [2.404x, 2.464x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.447x, 2.456x, 2.425x | 2.442x | [2.425x, 2.456x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.538x, 7.642x, 7.537x | 7.572x | [7.537x, 7.642x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 7.392x, 7.378x, 7.724x | 7.496x | [7.378x, 7.724x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.245x, 3.311x, 3.316x | 3.290x | [3.245x, 3.316x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.140x, 3.119x, 3.130x | 3.130x | [3.119x, 3.140x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.717x | 2.709x–2.728x | 4.133x | no | yes | fail |
| streaming | 2.710x | 2.699x–2.728x | 4.076x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (7.572x, CI lower 7.537x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
