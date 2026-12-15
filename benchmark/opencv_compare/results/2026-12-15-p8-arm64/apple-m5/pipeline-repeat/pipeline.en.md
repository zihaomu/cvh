# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 48 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-arm-squares-pipeline/pipeline-1.csv`; `sha256:06fa30c942ad2b0b34f3a9487f5d0169f268b938215f599b75a5e6031ba3890f`
  - `build-p8-arm-squares-pipeline/pipeline-2.csv`; `sha256:907ef9f7d93aa6aae8fb8597009c21742f246b8673d593a964208f2bd4e85c6d`
  - `build-p8-arm-squares-pipeline/pipeline-3.csv`; `sha256:123b812b60f356424a08bbf305827c572f5673aacf3fc548d043d227b1a4ec52`

## Source and build identity

- cvh: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1`; dirty=`false`; source state `sha256:3fb59ef371cd899abc816658b712166139fa5431aad2c609c09f84685649f148`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:1f2ab88f1e542b078ddc1428fbfc1757b2689397feff092043d4f1863dea9a54`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-arm-squares-pipeline/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-arm-squares-pipeline/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-arm-squares-pipeline/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.514x, 2.563x, 2.557x | 2.545x | [2.514x, 2.563x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.566x, 2.586x, 2.553x | 2.568x | [2.553x, 2.586x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.682x, 2.758x, 2.688x | 2.709x | [2.682x, 2.758x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.808x, 2.800x, 2.809x | 2.806x | [2.800x, 2.809x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.960x, 0.969x, 0.971x | 0.967x | [0.960x, 0.971x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.953x, 0.963x, 0.956x | 0.957x | [0.953x, 0.963x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.503x, 2.474x, 2.461x | 2.479x | [2.461x, 2.503x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.486x, 2.455x, 2.416x | 2.452x | [2.416x, 2.486x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.509x, 7.586x, 7.538x | 7.544x | [7.509x, 7.586x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 7.551x, 7.614x, 7.538x | 7.567x | [7.538x, 7.614x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | hot | 3.308x, 3.310x, 3.314x | 3.311x | [3.308x, 3.314x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 3.165x, 3.138x, 3.140x | 3.148x | [3.138x, 3.165x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.729x | 2.717x–2.743x | 4.152x | no | yes | fail |
| streaming | 2.718x | 2.705x–2.724x | 4.097x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (7.544x, CI lower 7.509x), PF5 streaming (7.567x, CI lower 7.538x), PF6 hot (3.311x, CI lower 3.308x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
