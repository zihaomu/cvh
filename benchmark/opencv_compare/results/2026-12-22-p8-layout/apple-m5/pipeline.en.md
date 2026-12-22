# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 32 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 32 with high elapsed-time CV, 0 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-1.csv`; `sha256:e8b4e15409cbd5624e71a678cfe497419978d8f4863688616f8a5ee894c1b754`
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-2.csv`; `sha256:056bce15ceaa4001fe0b56bfce3c2a1e16ed308c99344d4711ec62022d44db8b`
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-3.csv`; `sha256:f9b9d29f3391544b0e0256af47a4544d3a71ef2785a418132f427183025a8c19`

## Source and build identity

- cvh: `fd29f29a7b5e712da41b11998f8526cabfcc46c6`; dirty=`false`; source state `sha256:e427ef17a25e76e4bec14c2a7469e857e9045036ca15bf39b9d82c2025f1bb07`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:b84c483c4c05510d134644a92de61dd897ccf6ffca9e036035c62014b5fdfbca`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.565x, 2.570x, 2.576x | 2.570x | [2.565x, 2.576x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.519x, 2.565x, 2.666x | 2.582x | [2.519x, 2.666x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.700x, 2.699x, 2.784x | 2.727x | [2.699x, 2.784x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.724x, 2.797x, 2.770x | 2.764x | [2.724x, 2.797x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.908x, 1.899x, 1.948x | 1.919x | [1.899x, 1.948x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.880x, 1.880x, 1.887x | 1.882x | [1.880x, 1.887x] | 2/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.466x, 2.460x, 2.482x | 2.469x | [2.460x, 2.482x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.464x, 2.441x, 2.461x | 2.455x | [2.441x, 2.464x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.546x, 7.666x, 7.594x | 7.602x | [7.546x, 7.666x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 7.596x, 7.499x, 7.626x | 7.574x | [7.499x, 7.626x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.903x, 8.609x, 8.863x | 8.791x | [8.609x, 8.903x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 7.138x, 7.169x, 7.143x | 7.150x | [7.138x, 7.169x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.612x | 3.589x–3.642x | 5.443x | no | yes | fail |
| streaming | 3.483x | 3.463x–3.509x | 5.207x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (1.919x, CI lower 1.899x), PF5 hot (7.602x, CI lower 7.546x), PF6 hot (8.791x, CI lower 8.609x), PF6 streaming (7.150x, CI lower 7.138x).
- An edge-device claim requires measurements on two ARM Linux devices.
