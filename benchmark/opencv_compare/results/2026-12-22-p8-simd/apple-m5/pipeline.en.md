# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 65 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 65 with high elapsed-time CV, 0 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Process counters covered 65 unstable rows. CV exceeded 3% for instructions per frame in 0 rows, cycles per instruction in 31 and cycles per CPU nanosecond in 23. Counts can overlap. These process-wide measurements include helper threads and do not affect the stability decision.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-1.csv`; `sha256:fd55f521fca249681e9530da47ffd03dbcf864201af502fe4431f9690a612e15`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-2.csv`; `sha256:0a8e7a9fa4e278b80fd69a19f4694a09f88569a00ff97b37ddc6a6831a40948b`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-3.csv`; `sha256:619dc1ab1d3c08566121b44041f2f0175753e8bdf127f6c5422322f3f40218ae`

## Source and build identity

- cvh: `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`; dirty=`false`; source state `sha256:fcd050510b8aa0ab210eb9ac6dcf426ed4526c601e6190b70337c299918c9e28`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:694c9ca39cdff1e2601f1e2b466fbd5974c097929f8be212d2dd11dbb9162185`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.494x, 2.579x, 2.519x | 2.531x | [2.494x, 2.579x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.515x, 2.498x, 2.579x | 2.530x | [2.498x, 2.579x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.747x, 2.780x, 2.758x | 2.762x | [2.747x, 2.780x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.775x, 2.798x, 2.788x | 2.787x | [2.775x, 2.798x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.902x, 1.921x, 1.904x | 1.909x | [1.902x, 1.921x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.869x, 1.889x, 1.865x | 1.874x | [1.865x, 1.889x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF4 | hot | 2.451x, 2.474x, 2.455x | 2.460x | [2.451x, 2.474x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.430x, 2.460x, 2.455x | 2.448x | [2.430x, 2.460x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.516x, 7.558x, 7.548x | 7.540x | [7.516x, 7.558x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.480x, 7.558x, 7.502x | 7.513x | [7.480x, 7.558x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.816x, 8.892x, 8.878x | 8.862x | [8.816x, 8.892x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.107x, 7.091x, 7.077x | 7.092x | [7.077x, 7.107x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.605x | 3.583x–3.631x | 5.448x | no | yes | fail |
| streaming | 3.463x | 3.450x–3.471x | 5.199x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (1.909x, CI lower 1.902x), PF3 streaming (1.874x, CI lower 1.865x).
- An edge-device claim requires measurements on two ARM Linux devices.
