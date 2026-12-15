# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 5 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:db5ed86c51f2fa99f6b6817387e9b4cac2965a83a7dd568e5ff53ba61a8b3036`
  - `build-evidence/pipeline-2.csv`; `sha256:4fe786261f7546c94bb731258dc4229667862c0c4d569057dbbfb6b6261f986d`
  - `build-evidence/pipeline-3.csv`; `sha256:eda05564e11f9ba4197fde537ef111dc80ef71070d2fed77ae9479c77bd78f0b`

## Source and build identity

- cvh: `4e86ab19535fae4de74cd0790dcace461fdbaba6`; dirty=`false`; source state `sha256:520dd338645d1a878399bb193a1f9122e32d0bff07c071244b2bacfaf18ad2a1`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:2d09b41cffde5759902b1eef8e8d3bf986cf18e88a5ee5f5e4b3791795c76137); version `4.14.0-pre`.
- Host: `Intel(R) Xeon(R) 6975P-C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:76fa4aff06c2f80a7a7a33fa355c944c2b0eb787c3cb6b84e2dfc2061ea46de8`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.427x, 0.427x, 0.417x | 0.424x | [0.417x, 0.427x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.528x, 0.574x, 0.573x | 0.558x | [0.528x, 0.574x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.434x, 0.469x, 0.445x | 0.449x | [0.434x, 0.469x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.491x, 0.538x, 0.551x | 0.526x | [0.491x, 0.551x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.508x, 0.526x, 0.519x | 0.517x | [0.508x, 0.526x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.545x, 0.667x, 0.703x | 0.634x | [0.545x, 0.703x] | 0/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.477x, 0.476x, 0.477x | 0.477x | [0.476x, 0.477x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.520x, 0.592x, 0.600x | 0.570x | [0.520x, 0.600x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.735x, 3.872x, 3.853x | 3.820x | [3.735x, 3.872x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF5 | streaming | 3.723x, 4.077x, 4.126x | 3.971x | [3.723x, 4.126x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF6 | hot | 1.079x, 1.105x, 1.113x | 1.099x | [1.079x, 1.113x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 1.178x, 1.256x, 1.334x | 1.254x | [1.178x, 1.334x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.763x | 0.752x–0.774x | 2.000x | yes | no | fail |
| streaming | 0.899x | 0.828x–0.950x | 1.941x | no | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (3.820x, CI lower 3.735x), PF5 streaming (3.971x, CI lower 3.723x), PF6 streaming (1.254x, CI lower 1.178x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
