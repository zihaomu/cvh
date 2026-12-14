# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 2 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:572b4a8db3316b0671f664b36110ef64fdfa1dd89c7c406bddfc5ff4d422b0aa`
  - `build-evidence/pipeline-2.csv`; `sha256:cd7e4cae7b008dddd73960238a4a3fb9d11add5944a6bc347474926d85197e77`
  - `build-evidence/pipeline-3.csv`; `sha256:7b1ce446290e55bbfadc24da9a05075b462957b79c264cca1056ec99e970236c`

## Source and build identity

- cvh: `bb1364a4573d62f1fce1e03494afd733f15823f2`; dirty=`false`; source state `sha256:631f532612c9b8014cbcb6e4a34d4a9bca9b115c2e22472949a52bea061a4af8`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:5830ffb2d86e5bd41ff54435eb8dc93a7102dfefe91d0c2e243cbc466030e38e); version `4.14.0-pre`.
- Host: `AMD EPYC 7763 64-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:c3ef7ebfca06a5f00d56dea0ffb3f7bfae9f72063b5c1b4f2ebf89d3b7fb0350`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.344x, 0.335x, 0.345x | 0.341x | [0.335x, 0.345x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.352x, 0.352x, 0.352x | 0.352x | [0.352x, 0.352x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.381x, 0.378x, 0.367x | 0.375x | [0.367x, 0.381x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.385x, 0.385x, 0.390x | 0.387x | [0.385x, 0.390x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.394x, 0.401x, 0.402x | 0.399x | [0.394x, 0.402x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.439x, 0.445x, 0.452x | 0.445x | [0.439x, 0.452x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.364x, 0.369x, 0.371x | 0.368x | [0.364x, 0.371x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.371x, 0.379x, 0.371x | 0.374x | [0.371x, 0.379x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.104x, 3.100x, 2.997x | 3.066x | [2.997x, 3.104x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate |
| PF5 | streaming | 2.105x, 2.287x, 2.113x | 2.167x | [2.105x, 2.287x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF6 | hot | 0.693x, 0.714x, 0.713x | 0.706x | [0.693x, 0.714x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF6 | streaming | 0.670x, 0.726x, 0.678x | 0.691x | [0.670x, 0.726x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.586x | 0.585x–0.588x | 1.895x | no | no | fail |
| streaming | 0.569x | 0.561x–0.580x | 1.764x | yes | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 streaming (2.167x, CI lower 2.105x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
