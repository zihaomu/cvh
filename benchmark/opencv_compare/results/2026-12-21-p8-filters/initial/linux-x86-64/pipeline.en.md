# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 7 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/linux-x86-64/pipeline-1.csv`; `sha256:127747f4a05cfd3d164bbed6f9b7782b51288f49f1dcd37b3f1a1964ed90e006`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/linux-x86-64/pipeline-2.csv`; `sha256:7fe9ed386a52f4fc40273f4511d547683e1d3a6af6919155cfc3c5337a0821f0`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/linux-x86-64/pipeline-3.csv`; `sha256:1f2c0199a4f067107558f52132f73e8dcbf85d099d4645e792f8f7c95fd09f61`

## Source and build identity

- cvh: `3e6ab23495c9fabb9aee6e229c707f77e8f5e63d`; dirty=`false`; source state `sha256:8f870a267dbe11cd372f43e8605a59f4d1d5aa4f53c837bd894a5481145e210f`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:f1415ebb18291906984c6ff92f78cc27557aa0d070f5d68c356fa4c6aa1dba75); version `4.14.0-pre`.
- Host: `AMD EPYC 9V74 80-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:62954a414a6127b582be2bbc8089d7dadd02e447bb05f193c08a345e0b7a64b2`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/initial/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 1.015x, 1.008x, 1.014x | 1.012x | [1.008x, 1.015x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF1 | streaming | 1.025x, 1.010x, 1.006x | 1.013x | [1.006x, 1.025x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.130x, 1.127x, 1.167x | 1.141x | [1.127x, 1.167x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x |
| PF2 | streaming | 0.968x, 0.967x, 0.969x | 0.968x | [0.967x, 0.969x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 2.162x, 2.239x, 2.220x | 2.207x | [2.162x, 2.239x] | 2/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | fail: CV gate |
| PF3 | streaming | 1.676x, 1.699x, 1.710x | 1.695x | [1.676x, 1.710x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF4 | hot | 1.017x, 0.965x, 0.965x | 0.982x | [0.965x, 1.017x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | streaming | 0.959x, 0.981x, 0.976x | 0.972x | [0.959x, 0.981x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF5 | hot | 1.643x, 1.640x, 1.650x | 1.644x | [1.640x, 1.650x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | streaming | 1.407x, 1.406x, 1.402x | 1.405x | [1.402x, 1.407x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF6 | hot | 2.529x, 2.613x, 2.517x | 2.552x | [2.517x, 2.613x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF6 | streaming | 1.840x, 1.867x, 1.862x | 1.856x | [1.840x, 1.867x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 1.480x | 1.479x–1.480x | 5.011x | no | yes | fail |
| streaming | 1.271x | 1.266x–1.274x | 3.829x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 streaming (1.695x, CI lower 1.676x), PF5 hot (1.644x, CI lower 1.640x), PF5 streaming (1.405x, CI lower 1.402x), PF6 hot (2.552x, CI lower 2.517x).
- An edge-device claim requires measurements on two ARM Linux devices.
