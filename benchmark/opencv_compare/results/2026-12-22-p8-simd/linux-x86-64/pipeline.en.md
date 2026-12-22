# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 10 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 10 with high elapsed-time CV, 0 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/linux-x86-64/pipeline-1.csv`; `sha256:14cffcd24af3699f98b77c10cd6a95fab95f66e59ca8a6ea3d91ab6551cf53ab`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/linux-x86-64/pipeline-2.csv`; `sha256:0cabaedc5a72fc2606a689a076c696a9b4405d39e50e6d5c6e69eabd7d727156`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/linux-x86-64/pipeline-3.csv`; `sha256:a7da7b90b229617b08abe1ca81f515050f634e4d256736e7ce5da7ca446c73d4`

## Source and build identity

- cvh: `c0e16e0ba65e13e7e9f4283bdc6ecebe6b1a89b5`; dirty=`false`; source state `sha256:fcd050510b8aa0ab210eb9ac6dcf426ed4526c601e6190b70337c299918c9e28`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:00952aa518cc0b69c4457edfbf43b222cc9d4921f186e9838157feade7be82e0); version `4.14.0-pre`.
- Host: `AMD EPYC 9V45 96-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:1578ca406d3aed489641072a7c6cb68fe863ff42b1805ce0428d8b28e41241db`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.953x, 0.981x, 0.951x | 0.961x | [0.951x, 0.981x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF1 | streaming | 0.920x, 0.909x, 0.925x | 0.918x | [0.909x, 0.925x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.024x, 1.027x, 1.040x | 1.030x | [1.024x, 1.040x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.827x, 0.812x, 0.847x | 0.829x | [0.812x, 0.847x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 2.526x, 2.502x, 2.508x | 2.512x | [2.502x, 2.526x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF3 | streaming | 1.883x, 1.908x, 1.877x | 1.889x | [1.877x, 1.908x] | 2/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | fail: CV gate |
| PF4 | hot | 0.782x, 0.803x, 0.785x | 0.790x | [0.782x, 0.803x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.756x, 0.738x, 0.766x | 0.753x | [0.738x, 0.766x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 9.449x, 9.000x, 9.043x | 9.162x | [9.000x, 9.449x] | 3/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | pass: pass |
| PF5 | streaming | 4.056x, 4.039x, 4.242x | 4.111x | [4.039x, 4.242x] | 3/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | pass: pass |
| PF6 | hot | 10.414x, 10.930x, 10.524x | 10.620x | [10.414x, 10.930x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 3.594x, 3.712x, 3.700x | 3.668x | [3.594x, 3.712x] | 3/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.400x | 2.387x–2.417x | 8.240x | no | no | fail |
| streaming | 1.593x | 1.580x–1.614x | 4.599x | no | no | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (2.512x, CI lower 2.502x), PF5 hot (9.162x, CI lower 9.000x), PF5 streaming (4.111x, CI lower 4.039x), PF6 streaming (3.668x, CI lower 3.594x).
- An edge-device claim requires measurements on two ARM Linux devices.
