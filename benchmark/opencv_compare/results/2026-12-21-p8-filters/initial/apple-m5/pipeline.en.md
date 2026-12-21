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
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/apple-m5/pipeline-1.csv`; `sha256:a5925e5a149fac2b0ed99ba25ec46ec513ae78fabfbee36a57938bfd2ff6a8be`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/apple-m5/pipeline-2.csv`; `sha256:0cbc034ad7ac4bb75c56e57b4d64b5b26ad20eddeb757bf42a39f1ef072c60e9`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/apple-m5/pipeline-3.csv`; `sha256:c5fcc86fe921df7d2169d862516f39c71cbbf9851682468fc0e6b5e9471ffce1`

## Source and build identity

- cvh: `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d`; dirty=`false`; source state `sha256:8f870a267dbe11cd372f43e8605a59f4d1d5aa4f53c837bd894a5481145e210f`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:eddbc3980249f64a2334e95d8d60acbd83a337557bba79f17909ae7f6909e81a`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/apple-m5/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/apple-m5/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/apple-m5/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.585x, 2.587x, 2.559x | 2.577x | [2.559x, 2.587x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.598x, 2.608x, 2.604x | 2.603x | [2.598x, 2.608x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.797x, 2.806x, 2.799x | 2.801x | [2.797x, 2.806x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | pass: pass |
| PF2 | streaming | 2.817x, 2.818x, 2.830x | 2.821x | [2.817x, 2.830x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.940x, 1.924x, 1.950x | 1.938x | [1.924x, 1.950x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.914x, 1.896x, 1.875x | 1.895x | [1.875x, 1.914x] | 2/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.421x, 2.448x, 2.491x | 2.453x | [2.421x, 2.491x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF4 | streaming | 2.448x, 2.434x, 2.484x | 2.455x | [2.434x, 2.484x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.603x, 7.679x, 7.614x | 7.632x | [7.603x, 7.679x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.689x, 7.696x, 7.601x | 7.662x | [7.601x, 7.696x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.886x, 8.989x, 8.933x | 8.936x | [8.886x, 8.989x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.129x, 7.128x, 7.141x | 7.133x | [7.128x, 7.141x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.644x | 3.632x–3.651x | 5.417x | no | yes | fail |
| streaming | 3.509x | 3.507x–3.513x | 5.207x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF2 hot (2.801x, CI lower 2.797x), PF3 hot (1.938x, CI lower 1.924x), PF4 hot (2.453x, CI lower 2.421x), PF6 streaming (7.133x, CI lower 7.128x).
- An edge-device claim requires measurements on two ARM Linux devices.
