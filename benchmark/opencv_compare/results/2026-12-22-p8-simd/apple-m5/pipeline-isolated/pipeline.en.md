# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 55 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 55 with high elapsed-time CV, 2 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Process counters covered 55 unstable rows. CV exceeded 3% for instructions per frame in 0 rows, cycles per instruction in 13 and cycles per CPU nanosecond in 40. Counts can overlap. These process-wide measurements include helper threads and do not affect the stability decision.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-isolated/pipeline-1.csv`; `sha256:20fabc079e7fb90553239882e007b9fe2acdd5e181fad30fa23fe7522c67255f`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-isolated/pipeline-2.csv`; `sha256:5a2a1c659580429f57e3bf904cc588f16d139c1068f9702d638e756f24feba1c`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-isolated/pipeline-3.csv`; `sha256:37cd8bbf84f3c5b4a766218a27d5ea7feefc3ee19b740cd1f1ac67b6714f899c`

## Source and build identity

- cvh: `10d7de2bb2947339012c017d1909c94cf1e01229`; dirty=`false`; source state `sha256:999ba119897d0b3db0742352a1d4f6263ecc407b1b2223b64f90ebbab3e7f8a0`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:694c9ca39cdff1e2601f1e2b466fbd5974c097929f8be212d2dd11dbb9162185`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-isolated/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-isolated/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/apple-m5/pipeline-isolated/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.558x, 2.548x, 2.570x | 2.559x | [2.548x, 2.570x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.559x, 2.579x, 2.571x | 2.570x | [2.559x, 2.579x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.650x, 2.728x, 2.712x | 2.696x | [2.650x, 2.728x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.751x, 2.773x, 2.783x | 2.769x | [2.751x, 2.783x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.967x, 1.911x, 1.844x | 1.906x | [1.844x, 1.967x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.898x, 1.883x, 1.891x | 1.890x | [1.883x, 1.898x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.459x, 2.459x, 2.452x | 2.456x | [2.452x, 2.459x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.443x, 2.423x, 2.448x | 2.438x | [2.423x, 2.448x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.624x, 7.550x, 7.552x | 7.575x | [7.550x, 7.624x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.532x, 7.569x, 7.536x | 7.546x | [7.532x, 7.569x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.818x, 8.859x, 8.574x | 8.750x | [8.574x, 8.859x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 6.799x, 6.814x, 6.886x | 6.833x | [6.799x, 6.886x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.590x | 3.561x–3.607x | 5.475x | no | yes | fail |
| streaming | 3.452x | 3.445x–3.461x | 5.203x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (1.906x, CI lower 1.844x).
- An edge-device claim requires measurements on two ARM Linux devices.
