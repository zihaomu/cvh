# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 63 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-standalone/pipeline-1.csv`; `sha256:9df5acbf25d010e9111909560f5cce593761533a316bf8a299923781b9c7c7e9`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-standalone/pipeline-2.csv`; `sha256:6705be1cd61645a3e603f234b1546c581e261a042903c5e09055fa0f51935f1d`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-standalone/pipeline-3.csv`; `sha256:c917484d239fe6877e3d47c9477f131e7413f0ea094469945fb0cc0987ef701c`

## Source and build identity

- cvh: `dd9233a476e5d4eb3b17660e31b12efd84058ebf`; dirty=`false`; source state `sha256:4a6856a5ba3349fd8397dbd7a7d34e24d569633f26b7055835c4337b7b83697b`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:eddbc3980249f64a2334e95d8d60acbd83a337557bba79f17909ae7f6909e81a`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-standalone/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-standalone/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-standalone/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.593x, 2.520x, 2.705x | 2.605x | [2.520x, 2.705x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.587x, 2.604x, 2.630x | 2.607x | [2.587x, 2.630x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.800x, 2.801x, 2.822x | 2.808x | [2.800x, 2.822x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.798x, 2.798x, 2.840x | 2.812x | [2.798x, 2.840x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.918x, 1.937x, 1.944x | 1.933x | [1.918x, 1.944x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.880x, 1.926x, 1.895x | 1.900x | [1.880x, 1.926x] | 2/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.484x, 2.461x, 2.483x | 2.476x | [2.461x, 2.484x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.468x, 2.479x, 2.487x | 2.478x | [2.468x, 2.487x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.475x, 7.613x, 7.699x | 7.595x | [7.475x, 7.699x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.638x, 7.705x, 7.705x | 7.683x | [7.638x, 7.705x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.819x, 8.909x, 8.992x | 8.906x | [8.819x, 8.992x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.356x, 7.323x, 7.390x | 7.356x | [7.323x, 7.390x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.651x | 3.628x–3.696x | 5.510x | no | yes | fail |
| streaming | 3.535x | 3.515x–3.551x | 5.292x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (1.933x, CI lower 1.918x).
- An edge-device claim requires measurements on two ARM Linux devices.
