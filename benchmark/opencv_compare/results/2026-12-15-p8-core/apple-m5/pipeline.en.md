# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 41 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-core-evidence/pipeline-1.csv`; `sha256:ac05c9ec2bfde494655828bb9ceb1ac7a3584740fd90a46724dd6d7883372bc1`
  - `build-p8-core-evidence/pipeline-2.csv`; `sha256:378e91c7663d2eab3633f23189246bac25c1e16c224ae53ddd6fba6bd534631c`
  - `build-p8-core-evidence/pipeline-3.csv`; `sha256:ddd89b04a28c45b6db5d3b743d4e25a6b13c2929de5708948c32098ec6584215`

## Source and build identity

- cvh: `a3b06a7f7653f031a34da06d030c711c2a45b244`; dirty=`false`; source state `sha256:4a15f175be639abf75e29bfcff9925ac1086ed660ccab2b69cab69ae96cdb3d1`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:1167ec3c9a737013f9b169c5b6ec76cde028010459aca52688460076764f6487`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-core-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-core-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-core-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.560x, 2.558x, 2.547x | 2.555x | [2.547x, 2.560x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.559x, 2.576x, 2.557x | 2.564x | [2.557x, 2.576x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF2 | hot | 2.793x, 2.767x, 2.779x | 2.780x | [2.767x, 2.793x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.786x, 2.778x, 2.777x | 2.780x | [2.777x, 2.786x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | pass: pass |
| PF3 | hot | 0.974x, 0.974x, 0.966x | 0.971x | [0.966x, 0.974x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.956x, 0.947x, 0.954x | 0.952x | [0.947x, 0.956x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.465x, 2.442x, 2.444x | 2.450x | [2.442x, 2.465x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF4 | streaming | 2.462x, 2.454x, 2.444x | 2.453x | [2.444x, 2.462x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.576x, 6.684x, 7.582x | 7.268x | [6.684x, 7.582x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.524x, 7.499x, 7.505x | 7.509x | [7.499x, 7.524x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.323x, 3.324x, 3.360x | 3.336x | [3.323x, 3.360x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 3.240x, 3.185x, 3.160x | 3.195x | [3.160x, 3.240x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.725x | 2.684x–2.749x | 4.187x | no | yes | fail |
| streaming | 2.714x | 2.706x–2.724x | 4.112x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF1 streaming (2.564x, CI lower 2.557x), PF2 streaming (2.780x, CI lower 2.777x), PF4 hot (2.450x, CI lower 2.442x), PF6 hot (3.336x, CI lower 3.323x), PF6 streaming (3.195x, CI lower 3.160x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
