# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 1 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:2875952a9146790b30707cc0315ea9f1a43d3d8994ba2192a295f273bbec6389`
  - `build-evidence/pipeline-2.csv`; `sha256:12299319f7a637ac8e69cef8772a5d92f8acbfcc0746065c13c299a2cbfd5b7c`
  - `build-evidence/pipeline-3.csv`; `sha256:ed2fbe87b5eade6ae66522b07452bd85e5ad0ef0591c17e2482ab34178cd16f2`

## Source and build identity

- cvh: `8bcf50bb11a296d604a317ccee4f282da9aedf37`; dirty=`false`; source state `sha256:694844f5a03881d335696664b678aa69d1cb1500b10ba1e752b96772599a12b3`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:9331864e45a2751520879f4419b3be3986cfede1caa205e80d7e7b25c5e1fd00); version `4.14.0-pre`.
- Host: `INTEL(R) XEON(R) PLATINUM 8573C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:d0cabd70268a459cfa0dce83670727ffc88269bcdf291f3a512d304b9a1345b3`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.426x, 0.425x, 0.424x | 0.425x | [0.424x, 0.426x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.504x, 0.507x, 0.503x | 0.505x | [0.503x, 0.507x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.472x, 0.469x, 0.464x | 0.468x | [0.464x, 0.472x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.555x, 0.554x, 0.557x | 0.555x | [0.554x, 0.557x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.513x, 0.517x, 0.516x | 0.515x | [0.513x, 0.517x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.698x, 0.697x, 0.699x | 0.698x | [0.697x, 0.699x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.491x, 0.491x, 0.500x | 0.494x | [0.491x, 0.500x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.539x, 0.530x, 0.537x | 0.535x | [0.530x, 0.539x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.355x, 3.349x, 3.385x | 3.363x | [3.349x, 3.385x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate |
| PF5 | streaming | 3.455x, 3.469x, 3.491x | 3.472x | [3.455x, 3.491x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF6 | hot | 0.960x, 0.956x, 0.959x | 0.958x | [0.956x, 0.960x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 1.155x, 1.154x, 1.173x | 1.160x | [1.154x, 1.173x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.739x | 0.738x–0.741x | 1.994x | no | no | fail |
| streaming | 0.866x | 0.864x–0.869x | 1.913x | yes | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 streaming (3.472x, CI lower 3.455x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
