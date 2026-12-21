# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 6 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/linux-x86-64/pipeline-1.csv`; `sha256:ef7782212f3744687d24297c9b5ce21b0e2b58eb5a9699f13ba88eb8f94075d5`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/linux-x86-64/pipeline-2.csv`; `sha256:2730c16c4e6c89f82d09a0d79567adff8545fe58ca29c77e224a11ba71c68f43`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/linux-x86-64/pipeline-3.csv`; `sha256:a6d52df56cda981246a67a6ad8986a6f21d96b8848d3ae518ea512da033c4dd2`

## Source and build identity

- cvh: `3e5687bde264b23e628d3f7d2a6f338c2147387b`; dirty=`false`; source state `sha256:f3d1f6a9efee6a3f22f1f5d03ec5ac7505c3626f377b098cde06fcf1acb2991e`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:985d5b5d50cc238453c1eba1a7e842e5e302e68997df525f8878066782f83c9f); version `4.14.0-pre`.
- Host: `INTEL(R) XEON(R) PLATINUM 8573C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:2a6c320bfdd828e5243a2f910bf7f156de9e8a3495587fb957186f38dda869fb`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.502x, 2.487x, 2.480x | 2.490x | [2.480x, 2.502x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF1 | streaming | 2.784x, 2.799x, 2.797x | 2.793x | [2.784x, 2.799x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | hot | 2.537x, 2.580x, 2.596x | 2.571x | [2.537x, 2.596x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | streaming | 2.630x, 2.635x, 2.653x | 2.639x | [2.630x, 2.653x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF3 | hot | 2.665x, 2.643x, 2.661x | 2.656x | [2.643x, 2.665x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF3 | streaming | 2.085x, 2.031x, 2.054x | 2.056x | [2.031x, 2.085x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF4 | hot | 1.594x, 1.594x, 1.594x | 1.594x | [1.594x, 1.594x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF4 | streaming | 1.716x, 1.618x, 1.725x | 1.685x | [1.618x, 1.725x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | hot | 4.380x, 4.478x, 4.505x | 4.454x | [4.380x, 4.505x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | streaming | 4.080x, 4.088x, 4.097x | 4.088x | [4.080x, 4.097x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF6 | hot | 5.379x, 5.376x, 5.423x | 5.393x | [5.376x, 5.423x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 3.788x, 3.701x, 3.951x | 3.812x | [3.701x, 3.951x] | 0/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.944x | 2.932x–2.956x | 8.395x | no | yes | fail |
| streaming | 2.712x | 2.675x–2.743x | 6.370x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF1 hot (2.490x, CI lower 2.480x), PF1 streaming (2.793x, CI lower 2.784x), PF2 hot (2.571x, CI lower 2.537x), PF2 streaming (2.639x, CI lower 2.630x), PF3 hot (2.656x, CI lower 2.643x), PF3 streaming (2.056x, CI lower 2.031x), PF4 hot (1.594x, CI lower 1.594x), PF4 streaming (1.685x, CI lower 1.618x), PF5 hot (4.454x, CI lower 4.380x), PF5 streaming (4.088x, CI lower 4.080x).
- An edge-device claim requires measurements on two ARM Linux devices.
