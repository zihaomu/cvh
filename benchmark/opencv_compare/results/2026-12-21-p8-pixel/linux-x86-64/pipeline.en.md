# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 30 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/linux-x86-64/pipeline-1.csv`; `sha256:b093926d53463420a1b6be6e6fb97befb4488ac928b4ca79f207ae6e7bdef49f`
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/linux-x86-64/pipeline-2.csv`; `sha256:078c613c089f74b40492e75dd1feca8e653f9cf64db4a168aa7ec03e33fbff29`
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/linux-x86-64/pipeline-3.csv`; `sha256:42e14e3e98085eeab449d3b1a22aa5eb8faf716241cd1bf63f3b9979b714eada`

## Source and build identity

- cvh: `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`; dirty=`false`; source state `sha256:26c920424437b10f7405475b992750147a3a0ebfc6a21c35978f9110533f71b4`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:fc2f1ddc088c7f56141fcacbbd371638d110125d95f0b2d831f3c1526053b919); version `4.14.0-pre`.
- Host: `AMD EPYC 9V45 96-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:c624f6403dd459c626748eede00d21226ddaf619142ee468e7871a1a3cc71e69`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.951x, 0.948x, 0.960x | 0.953x | [0.948x, 0.960x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.878x, 0.863x, 0.860x | 0.867x | [0.860x, 0.878x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.029x, 1.032x, 0.998x | 1.020x | [0.998x, 1.032x] | 0/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.746x, 0.748x, 0.754x | 0.749x | [0.746x, 0.754x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 2.576x, 2.574x, 2.520x | 2.557x | [2.520x, 2.576x] | 2/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | fail: CV gate |
| PF3 | streaming | 1.808x, 1.814x, 1.844x | 1.822x | [1.808x, 1.844x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF4 | hot | 0.795x, 0.786x, 0.817x | 0.799x | [0.786x, 0.817x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.734x, 0.732x, 0.777x | 0.747x | [0.732x, 0.777x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 9.249x, 9.100x, 9.030x | 9.126x | [9.030x, 9.249x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF5 | streaming | 4.110x, 4.213x, 4.237x | 4.186x | [4.110x, 4.237x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF6 | hot | 10.696x, 10.493x, 10.394x | 10.527x | [10.394x, 10.696x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 3.656x, 3.737x, 3.760x | 3.717x | [3.656x, 3.760x] | 2/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.399x | 2.387x–2.415x | 8.364x | no | no | fail |
| streaming | 1.548x | 1.535x–1.567x | 4.616x | no | no | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 streaming (1.822x, CI lower 1.808x).
- An edge-device claim requires measurements on two ARM Linux devices.
