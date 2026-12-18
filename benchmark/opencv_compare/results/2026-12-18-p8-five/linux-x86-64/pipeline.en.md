# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 13 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64/pipeline-1.csv`; `sha256:6d102db9cc5484e47fd890b32300a0849f74d561f616eb1552fc0d4a3781b43a`
  - `benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64/pipeline-2.csv`; `sha256:409936588f895cc3c8269b8af89976151cff93e80ba99e9c3f9d97226ccea7ff`
  - `benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64/pipeline-3.csv`; `sha256:72d1411725c0be2ad95220315db0516d0ac72452573972aaed876f5493ea2fc7`

## Source and build identity

- cvh: `8b100a290d6f50a32e35d359cf3a8464d433e813`; dirty=`false`; source state `sha256:433ae493eeb10b3e55fa095702cf6b29f0f18b56aa95c558b99974ece78335e7`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:403eea8c39854c90943eab16bba82fe09d3e834bf441849884e29d33708cfd75); version `4.14.0-pre`.
- Host: `Intel(R) Xeon(R) 6973P-C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:6c70ace0b5c6c71e181836732bc58555c6c99c0f6420922a6e160c20ea84ef4a`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-18-p8-five/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.614x, 2.641x, 2.580x | 2.611x | [2.580x, 2.641x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF1 | streaming | 2.959x, 3.044x, 2.991x | 2.998x | [2.959x, 3.044x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | hot | 2.688x, 2.706x, 2.701x | 2.698x | [2.688x, 2.706x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | streaming | 2.613x, 2.607x, 2.619x | 2.613x | [2.607x, 2.619x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF3 | hot | 2.743x, 2.671x, 2.726x | 2.713x | [2.671x, 2.743x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF3 | streaming | 1.795x, 1.877x, 1.839x | 1.837x | [1.795x, 1.877x] | 0/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF4 | hot | 1.777x, 1.782x, 1.785x | 1.781x | [1.777x, 1.785x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF4 | streaming | 1.988x, 2.040x, 2.020x | 2.016x | [1.988x, 2.040x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | hot | 4.646x, 4.785x, 4.804x | 4.744x | [4.646x, 4.804x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | streaming | 4.333x, 4.378x, 4.434x | 4.382x | [4.333x, 4.434x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF6 | hot | 1.243x, 1.219x, 1.242x | 1.235x | [1.219x, 1.243x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 1.416x, 1.421x, 1.464x | 1.434x | [1.416x, 1.464x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.417x | 2.414x–2.423x | 6.095x | no | yes | fail |
| streaming | 2.381x | 2.352x–2.396x | 4.805x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF1 hot (2.611x, CI lower 2.580x), PF1 streaming (2.998x, CI lower 2.959x), PF2 hot (2.698x, CI lower 2.688x), PF3 hot (2.713x, CI lower 2.671x), PF4 hot (1.781x, CI lower 1.777x), PF4 streaming (2.016x, CI lower 1.988x), PF5 hot (4.744x, CI lower 4.646x), PF5 streaming (4.382x, CI lower 4.333x), PF6 streaming (1.434x, CI lower 1.416x).
- An edge-device claim requires measurements on two ARM Linux devices.
