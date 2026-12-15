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
  - `build-evidence/pipeline-1.csv`; `sha256:da50a1d36662f10400d9aa50dfe7fbaba054845c9cb74d8e65ce0faf092d71f2`
  - `build-evidence/pipeline-2.csv`; `sha256:99f0ced24e26f43acef42a1391338de99815541b2fb65294ab413a056ca757b0`
  - `build-evidence/pipeline-3.csv`; `sha256:c433004d29c51c20306b10c4cbacd418aa70493a44fe122d1f8300dbce8f3bea`

## Source and build identity

- cvh: `898c8e0647af863e3664a0dab3f6d7aa3eec3379`; dirty=`false`; source state `sha256:31ad8398b3245f750062b9d2e50fa1685dc9136ece75fd3cabdc17ece491f9e5`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:be5473b2648c7af69ce181dc8fd95e70df215a51a8cf1f08dd8968682546fd44); version `4.14.0-pre`.
- Host: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:f31c85d168a0b8dfb05367ab91c8a3beb17b1153fda52703681a1825e5c27380`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.391x, 0.390x, 0.403x | 0.395x | [0.390x, 0.403x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.441x, 0.449x, 0.456x | 0.449x | [0.441x, 0.456x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.413x, 0.431x, 0.438x | 0.427x | [0.413x, 0.438x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.485x, 0.498x, 0.504x | 0.496x | [0.485x, 0.504x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.443x, 0.451x, 0.462x | 0.452x | [0.443x, 0.462x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.535x, 0.563x, 0.557x | 0.552x | [0.535x, 0.563x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.442x, 0.473x, 0.464x | 0.459x | [0.442x, 0.473x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.448x, 0.473x, 0.489x | 0.469x | [0.448x, 0.489x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.534x, 3.709x, 3.779x | 3.672x | [3.534x, 3.779x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF5 | streaming | 3.482x, 3.547x, 3.578x | 3.535x | [3.482x, 3.578x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF6 | hot | 1.022x, 1.061x, 1.113x | 1.065x | [1.022x, 1.113x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 1.166x, 1.233x, 1.210x | 1.203x | [1.166x, 1.233x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.718x | 0.697x–0.736x | 1.899x | no | no | fail |
| streaming | 0.791x | 0.770x–0.805x | 1.823x | yes | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (3.672x, CI lower 3.534x), PF5 streaming (3.535x, CI lower 3.482x), PF6 streaming (1.203x, CI lower 1.166x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
