# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 39 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 39 with high elapsed-time CV, 0 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/linux-x86-64/pipeline-1.csv`; `sha256:ab0b8da24c5d070ad05dcb4c08bc97b4fc34511c2144093be377897df4692ab5`
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/linux-x86-64/pipeline-2.csv`; `sha256:aa669d10292848c995261459afd15dcb58f78f9d30a0a9f9e55682cef627a66a`
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/linux-x86-64/pipeline-3.csv`; `sha256:a8f21aad6dad9847e7f26415cad0a777f0f0408c30736f19a9b355da87aef682`

## Source and build identity

- cvh: `fd29f29a7b5e712da41b11998f8526cabfcc46c6`; dirty=`false`; source state `sha256:e427ef17a25e76e4bec14c2a7469e857e9045036ca15bf39b9d82c2025f1bb07`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:196df7b6318abc651aa11bd1a5413d3b8b6e0030622d8d86c1e3fe06f2771760); version `4.14.0-pre`.
- Host: `AMD EPYC 9V45 96-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:4294f7fb5801bf5411c3c6554002a7a8a201e5d449eb038f2ecfb9c60eb4a25d`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.943x, 0.957x, 0.971x | 0.957x | [0.943x, 0.971x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.894x, 0.873x, 0.911x | 0.893x | [0.873x, 0.911x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.065x, 1.067x, 1.038x | 1.057x | [1.038x, 1.067x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.823x, 0.784x, 0.796x | 0.801x | [0.784x, 0.823x] | 0/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 2.482x, 2.496x, 2.554x | 2.511x | [2.482x, 2.554x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF3 | streaming | 1.865x, 1.834x, 1.841x | 1.847x | [1.834x, 1.865x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF4 | hot | 0.784x, 0.771x, 0.768x | 0.775x | [0.768x, 0.784x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.777x, 0.754x, 0.747x | 0.759x | [0.747x, 0.777x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 8.824x, 8.790x, 9.004x | 8.872x | [8.790x, 9.004x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF5 | streaming | 4.303x, 4.199x, 4.232x | 4.244x | [4.199x, 4.303x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF6 | hot | 10.182x, 10.785x, 11.029x | 10.659x | [10.182x, 11.029x] | 1/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 3.719x, 3.758x, 3.713x | 3.730x | [3.713x, 3.758x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.389x | 2.366x–2.411x | 8.265x | no | no | fail |
| streaming | 1.585x | 1.569x–1.605x | 4.629x | no | no | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (2.511x, CI lower 2.482x), PF3 streaming (1.847x, CI lower 1.834x).
- An edge-device claim requires measurements on two ARM Linux devices.
