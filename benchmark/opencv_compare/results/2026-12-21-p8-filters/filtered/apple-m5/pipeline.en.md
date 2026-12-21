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
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-1.csv`; `sha256:4cf5a53778a8d6dfe2756617f28418cacefd1b61319e0674045e2a5a904214c0`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-2.csv`; `sha256:76cd8995f9edc9ff483307f0c475accfbc4fec19edaf980748decfd327ae45bb`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-3.csv`; `sha256:3a5161bafba71bcda9a890574e37bd38917877c670f99a2d8ab45246ef3477cb`

## Source and build identity

- cvh: `dd9233a476e5d4eb3b17660e31b12efd84058ebf`; dirty=`false`; source state `sha256:4a6856a5ba3349fd8397dbd7a7d34e24d569633f26b7055835c4337b7b83697b`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:eddbc3980249f64a2334e95d8d60acbd83a337557bba79f17909ae7f6909e81a`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.607x, 2.605x, 2.587x | 2.600x | [2.587x, 2.607x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.617x, 2.621x, 2.633x | 2.624x | [2.617x, 2.633x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.849x, 2.868x, 2.795x | 2.837x | [2.795x, 2.868x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.845x, 2.862x, 2.818x | 2.842x | [2.818x, 2.862x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.952x, 1.953x, 1.935x | 1.947x | [1.935x, 1.953x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF3 | streaming | 1.893x, 1.885x, 1.886x | 1.888x | [1.885x, 1.893x] | 2/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.488x, 2.513x, 2.496x | 2.499x | [2.488x, 2.513x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF4 | streaming | 2.470x, 2.490x, 2.485x | 2.482x | [2.470x, 2.490x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.589x, 7.653x, 7.619x | 7.620x | [7.589x, 7.653x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.518x, 7.601x, 7.619x | 7.579x | [7.518x, 7.619x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | hot | 8.848x, 9.015x, 8.956x | 8.939x | [8.848x, 9.015x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 7.285x, 7.434x, 7.337x | 7.352x | [7.285x, 7.434x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.670x | 3.655x–3.691x | 5.467x | no | yes | fail |
| streaming | 3.534x | 3.522x–3.547x | 5.240x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF4 hot (2.499x, CI lower 2.488x), PF5 streaming (7.579x, CI lower 7.518x), PF6 hot (8.939x, CI lower 8.848x), PF6 streaming (7.352x, CI lower 7.285x).
- An edge-device claim requires measurements on two ARM Linux devices.
