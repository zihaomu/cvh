# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 0 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:d207a5d8ffea964271d67bf3f4bcc3918636edee847ec9f131f35e3fb94ca144`
  - `build-evidence/pipeline-2.csv`; `sha256:37db4486f9ee62b265847a256be4134b2e66428f42a2969a6b5d1bb5b07214e0`
  - `build-evidence/pipeline-3.csv`; `sha256:2218d5f55aefaf45f8339092360f43ad30445e6af422c5cf71478684d9b06cd9`

## Source and build identity

- cvh: `742cfe43bf5e2d16145d05e28c1a5b1cf1b7d3a1`; dirty=`false`; source state `sha256:3fb59ef371cd899abc816658b712166139fa5431aad2c609c09f84685649f148`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:304c6fda4bf8fff623ac186507d0a7ee66b81e8185c0ea5e3881081633d472cb); version `4.14.0-pre`.
- Host: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:261ea951327f496bb60d733e554630a2ff8217e7e64bf52edccc0740a801d221`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.392x, 0.394x, 0.402x | 0.396x | [0.392x, 0.402x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.456x, 0.456x, 0.461x | 0.458x | [0.456x, 0.461x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.432x, 0.432x, 0.438x | 0.434x | [0.432x, 0.438x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.503x, 0.511x, 0.518x | 0.510x | [0.503x, 0.518x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.464x, 0.463x, 0.470x | 0.466x | [0.463x, 0.470x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.555x, 0.572x, 0.566x | 0.564x | [0.555x, 0.572x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.459x, 0.440x, 0.449x | 0.449x | [0.440x, 0.459x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.488x, 0.483x, 0.486x | 0.486x | [0.483x, 0.488x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.708x, 3.651x, 3.764x | 3.708x | [3.651x, 3.764x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF5 | streaming | 3.547x, 3.572x, 3.565x | 3.562x | [3.547x, 3.572x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF6 | hot | 1.040x, 1.033x, 1.055x | 1.043x | [1.033x, 1.055x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 1.202x, 1.201x, 1.233x | 1.212x | [1.201x, 1.233x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.720x | 0.713x–0.727x | 1.886x | yes | no | fail |
| streaming | 0.807x | 0.801x–0.813x | 1.810x | yes | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (3.708x, CI lower 3.651x), PF5 streaming (3.562x, CI lower 3.547x), PF6 streaming (1.212x, CI lower 1.201x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
