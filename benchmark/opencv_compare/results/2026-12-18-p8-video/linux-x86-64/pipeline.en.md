# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 20 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-18-p8-video/linux-x86-64/pipeline-1.csv`; `sha256:d600876f37ccf6536a4ca6329db978f7d6a72df4166cbdd2141ef105847c89ea`
  - `benchmark/opencv_compare/results/2026-12-18-p8-video/linux-x86-64/pipeline-2.csv`; `sha256:42bb3ca81330febdcbc0e619c891a00d14d2e77d75e67b287689dda8bba9b36f`
  - `benchmark/opencv_compare/results/2026-12-18-p8-video/linux-x86-64/pipeline-3.csv`; `sha256:2b718019eb36bd71456dbc3b1981913ea706bcee9b03aab51664dccf10bbe05d`

## Source and build identity

- cvh: `aca6f6624a9b8d27f58e367f6657359702945b96`; dirty=`false`; source state `sha256:3764e107f31fe9fb64f0d849ff3a3a1fc722fa843ae0761e3a4d60b95b3b61cb`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:3ed829e9f93a1377024f792641861ca7cfce922b04607fd8e3d66a1b43280435); version `4.14.0-pre`.
- Host: `AMD EPYC 9V74 80-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:affdd548cee17b05a783bdca6d6f2c5025e5052a6f272e249a17753c360eb797`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-video/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-video/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-video/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 1.027x, 1.046x, 1.064x | 1.045x | [1.027x, 1.064x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF1 | streaming | 1.023x, 0.977x, 1.033x | 1.011x | [0.977x, 1.033x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.114x, 1.064x, 1.105x | 1.094x | [1.064x, 1.114x] | 0/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | streaming | 0.940x, 0.925x, 0.942x | 0.935x | [0.925x, 0.942x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 1.127x, 1.148x, 1.143x | 1.139x | [1.127x, 1.148x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; other cache mode < 0.90x |
| PF3 | streaming | 0.640x, 0.618x, 0.642x | 0.633x | [0.618x, 0.642x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 1.075x, 1.017x, 0.995x | 1.028x | [0.995x, 1.075x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | streaming | 0.987x, 0.979x, 0.972x | 0.980x | [0.972x, 0.987x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF5 | hot | 1.663x, 1.691x, 1.677x | 1.677x | [1.663x, 1.691x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | streaming | 1.375x, 1.358x, 1.379x | 1.370x | [1.358x, 1.379x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF6 | hot | 2.630x, 2.477x, 2.563x | 2.556x | [2.477x, 2.630x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 1.809x, 1.793x, 1.797x | 1.800x | [1.793x, 1.809x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 1.338x | 1.326x–1.350x | 4.333x | no | yes | fail |
| streaming | 1.063x | 1.049x–1.071x | 3.110x | no | no | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF5 hot (1.677x, CI lower 1.663x), PF5 streaming (1.370x, CI lower 1.358x), PF6 streaming (1.800x, CI lower 1.793x).
- An edge-device claim requires measurements on two ARM Linux devices.
