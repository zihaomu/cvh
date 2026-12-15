# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 3 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:4d2b86f817fbe744c778de73648e50e32240fa95a26b94ea1167ce7b47faca6d`
  - `build-evidence/pipeline-2.csv`; `sha256:2ceca06c00cc9b0524ebd6c93bcda8fc14b785a947cc84566a54bfea0f8ae359`
  - `build-evidence/pipeline-3.csv`; `sha256:c4f8037029afe75b1a17af2c6aa38b6c3bab17151378ad266982fead18cb2f94`

## Source and build identity

- cvh: `a3b06a7f7653f031a34da06d030c711c2a45b244`; dirty=`false`; source state `sha256:4a15f175be639abf75e29bfcff9925ac1086ed660ccab2b69cab69ae96cdb3d1`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:aad6f7f70017f650112186d9411ecb25319ebc54d00db1c41dbda301ed61736b); version `4.14.0-pre`.
- Host: `INTEL(R) XEON(R) PLATINUM 8573C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:27103996ed8a41a5eecb777c1e3b5cd26a70f0ebc44dd12e8b82c8d5bde632f7`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.418x, 0.420x, 0.416x | 0.418x | [0.416x, 0.420x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.491x, 0.490x, 0.485x | 0.488x | [0.485x, 0.491x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.449x, 0.445x, 0.445x | 0.446x | [0.445x, 0.449x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.508x, 0.482x, 0.499x | 0.496x | [0.482x, 0.508x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.519x, 0.513x, 0.510x | 0.514x | [0.510x, 0.519x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.620x, 0.674x, 0.627x | 0.640x | [0.620x, 0.674x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.462x, 0.461x, 0.464x | 0.462x | [0.461x, 0.464x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.522x, 0.526x, 0.526x | 0.525x | [0.522x, 0.526x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.289x, 3.282x, 3.300x | 3.290x | [3.282x, 3.300x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF5 | streaming | 3.332x, 3.433x, 3.400x | 3.388x | [3.332x, 3.433x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate |
| PF6 | hot | 0.954x, 0.911x, 0.947x | 0.937x | [0.911x, 0.954x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 1.089x, 1.093x, 1.086x | 1.089x | [1.086x, 1.093x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.718x | 0.714x–0.721x | 1.973x | yes | no | fail |
| streaming | 0.818x | 0.815x–0.824x | 1.920x | no | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (3.290x, CI lower 3.282x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
