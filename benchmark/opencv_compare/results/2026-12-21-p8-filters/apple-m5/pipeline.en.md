# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 67 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5/pipeline-1.csv`; `sha256:d1cf5250044e6219f695e077a022d992e600e1bf83fe5f00612da61e1da5a3c7`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5/pipeline-2.csv`; `sha256:1c4835a0decde461f75b5613fd49eb12416f154174b64b0f1243e22f5323cfc0`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5/pipeline-3.csv`; `sha256:29b5188f7aee5691dcf4b7a2b6b503cffbeade25425f953a827c6f3fba982e24`

## Source and build identity

- cvh: `3e5687bde264b23e628d3f7d2a6f338c2147387b`; dirty=`false`; source state `sha256:f3d1f6a9efee6a3f22f1f5d03ec5ac7505c3626f377b098cde06fcf1acb2991e`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:eddbc3980249f64a2334e95d8d60acbd83a337557bba79f17909ae7f6909e81a`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/apple-m5/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.641x, 2.671x, 2.639x | 2.650x | [2.639x, 2.671x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.638x, 2.668x, 2.626x | 2.644x | [2.626x, 2.668x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.961x, 2.879x, 2.836x | 2.891x | [2.836x, 2.961x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.885x, 2.897x, 2.822x | 2.868x | [2.822x, 2.897x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.956x, 1.975x, 1.940x | 1.957x | [1.940x, 1.975x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.916x, 1.927x, 1.915x | 1.919x | [1.915x, 1.927x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.502x, 2.532x, 2.528x | 2.521x | [2.502x, 2.532x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.480x, 2.554x, 2.526x | 2.520x | [2.480x, 2.554x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF5 | hot | 7.647x, 7.844x, 7.821x | 7.770x | [7.647x, 7.844x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 8.019x, 7.775x, 7.731x | 7.841x | [7.731x, 8.019x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 9.026x, 9.731x, 9.147x | 9.297x | [9.026x, 9.731x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.579x, 8.233x, 7.646x | 7.814x | [7.579x, 8.233x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.739x | 3.715x–3.784x | 5.496x | no | yes | fail |
| streaming | 3.619x | 3.584x–3.668x | 5.314x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (1.957x, CI lower 1.940x), PF4 streaming (2.520x, CI lower 2.480x).
- An edge-device claim requires measurements on two ARM Linux devices.
