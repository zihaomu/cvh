# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 58 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-18-p8-video/apple-m5/pipeline-isolated/pipeline-1.csv`; `sha256:972ce637338cfbc994444189a46950e9238ba841d5117c80e94b43a3e86ddcb9`
  - `benchmark/opencv_compare/results/2026-12-18-p8-video/apple-m5/pipeline-isolated/pipeline-2.csv`; `sha256:e509a2c3c6c1a5aeb6525b1ed456cd39794aaea706b7d582304b69e033e5417e`
  - `benchmark/opencv_compare/results/2026-12-18-p8-video/apple-m5/pipeline-isolated/pipeline-3.csv`; `sha256:5c77b80e0aa4e79cfbac1b9dbad0a04a7a6cd9b1edfc3eb5cfab0dcd6d7e56d6`

## Source and build identity

- cvh: `aca6f6624a9b8d27f58e367f6657359702945b96`; dirty=`false`; source state `sha256:3764e107f31fe9fb64f0d849ff3a3a1fc722fa843ae0761e3a4d60b95b3b61cb`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:0c5bf37fe580f8284af15772fb3101b14f3ccd695287226b31be6c67d25e26c3`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-video/apple-m5/pipeline-isolated/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-video/apple-m5/pipeline-isolated/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-video/apple-m5/pipeline-isolated/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.582x, 2.549x, 2.545x | 2.559x | [2.545x, 2.582x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.606x, 2.618x, 2.617x | 2.614x | [2.606x, 2.618x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.792x, 2.806x, 2.807x | 2.801x | [2.792x, 2.807x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.773x, 2.835x, 2.789x | 2.799x | [2.773x, 2.835x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | pass: pass |
| PF3 | hot | 0.988x, 0.993x, 0.978x | 0.986x | [0.978x, 0.993x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.975x, 0.976x, 0.960x | 0.971x | [0.960x, 0.976x] | 0/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.488x, 2.495x, 2.464x | 2.482x | [2.464x, 2.495x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.472x, 2.484x, 2.506x | 2.487x | [2.472x, 2.506x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.629x, 7.638x, 7.669x | 7.646x | [7.629x, 7.669x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.618x, 7.673x, 7.560x | 7.617x | [7.560x, 7.673x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.904x, 8.978x, 8.932x | 8.938x | [8.904x, 8.978x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.034x, 7.191x, 7.084x | 7.102x | [7.034x, 7.191x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.260x | 3.251x–3.267x | 4.877x | no | yes | fail |
| streaming | 3.138x | 3.126x–3.158x | 4.657x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF2 streaming (2.799x, CI lower 2.773x).
- An edge-device claim requires measurements on two ARM Linux devices.
