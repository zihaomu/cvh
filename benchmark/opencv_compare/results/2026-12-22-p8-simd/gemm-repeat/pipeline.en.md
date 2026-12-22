# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 12 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 12 with high elapsed-time CV, 0 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/gemm-repeat/pipeline-1.csv`; `sha256:185fb93d42f12b27608d2368e50b2e593f08866a4ef6a67e26a4e03c8f52fb8e`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/gemm-repeat/pipeline-2.csv`; `sha256:ef0efbcfb6c10843c779bfe1783445a2bc4a04786cb02b4bfdb28156f1ec59a4`
  - `benchmark/opencv_compare/results/2026-12-22-p8-simd/gemm-repeat/pipeline-3.csv`; `sha256:1e5a40295eaf393425ed1575af25645dd58367753b04c733e5d5b6ad904ca987`

## Source and build identity

- cvh: `1a48656edd0d9dd809c849fcbfb4aa93819dfa45`; dirty=`false`; source state `sha256:7e0cc50db680d1603cf63e97b5148d5880cfc29a4ab0ad84a2dd1cf7d9298157`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:30fbee9e79f1d19e36c3a87ef667dfa897d08eef4269e16c98ce16f95219a459); version `4.14.0-pre`.
- Host: `Intel(R) Xeon(R) 6975P-C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:3d158ccde0b88bc5550d74c0e51820ed4fb064556df38af7f7de286e58915123`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/gemm-repeat/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/gemm-repeat/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-simd/gemm-repeat/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.487x, 2.486x, 2.502x | 2.492x | [2.486x, 2.502x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF1 | streaming | 3.114x, 3.107x, 3.070x | 3.097x | [3.070x, 3.114x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | hot | 2.606x, 2.520x, 2.616x | 2.580x | [2.520x, 2.616x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | streaming | 2.597x, 2.613x, 2.704x | 2.638x | [2.597x, 2.704x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF3 | hot | 2.646x, 2.668x, 2.641x | 2.652x | [2.641x, 2.668x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF3 | streaming | 1.818x, 1.788x, 1.796x | 1.800x | [1.788x, 1.818x] | 1/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | fail: CV gate |
| PF4 | hot | 1.723x, 1.714x, 1.800x | 1.745x | [1.714x, 1.800x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF4 | streaming | 1.901x, 1.860x, 2.013x | 1.924x | [1.860x, 2.013x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | hot | 5.685x, 6.126x, 5.689x | 5.830x | [5.685x, 6.126x] | 3/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | pass: pass |
| PF5 | streaming | 5.339x, 5.367x, 5.483x | 5.396x | [5.339x, 5.483x] | 1/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |
| PF6 | hot | 6.400x, 6.595x, 6.328x | 6.440x | [6.328x, 6.595x] | 3/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | pass: pass |
| PF6 | streaming | 4.314x, 4.521x, 4.333x | 4.389x | [4.314x, 4.521x] | 0/3 | packed-f32-nearest-x2-nchw-avx2 | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.221x | 3.201x–3.240x | 8.388x | yes | yes | pass |
| streaming | 2.958x | 2.939x–2.989x | 5.870x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot passed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF1 hot (2.492x, CI lower 2.486x), PF1 streaming (3.097x, CI lower 3.070x), PF2 hot (2.580x, CI lower 2.520x), PF3 hot (2.652x, CI lower 2.641x), PF4 hot (1.745x, CI lower 1.714x), PF4 streaming (1.924x, CI lower 1.860x), PF5 hot (5.830x, CI lower 5.685x), PF6 hot (6.440x, CI lower 6.328x).
- An edge-device claim requires measurements on two ARM Linux devices.
