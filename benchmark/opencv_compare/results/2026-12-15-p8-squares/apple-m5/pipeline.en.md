# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 21 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-rows-evidence/pipeline-1.csv`; `sha256:431ce31a7d9138de63629ba0929f031b02e2f99a5e6abb913ab2b2f5029c3d7a`
  - `build-p8-rows-evidence/pipeline-2.csv`; `sha256:26d95df251ec3d331fc1d3193d680c8043117a94dbfbf461c660a2b9b8681021`
  - `build-p8-rows-evidence/pipeline-3.csv`; `sha256:db9d8b30e6e0e76cd2429bf5bf072d65faefcb236b1c61677e309b9b358b04ab`

## Source and build identity

- cvh: `898c8e0647af863e3664a0dab3f6d7aa3eec3379`; dirty=`false`; source state `sha256:31ad8398b3245f750062b9d2e50fa1685dc9136ece75fd3cabdc17ece491f9e5`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:1f2ab88f1e542b078ddc1428fbfc1757b2689397feff092043d4f1863dea9a54`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-rows-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-rows-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-rows-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.552x, 2.579x, 2.565x | 2.565x | [2.552x, 2.579x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.572x, 2.588x, 2.566x | 2.575x | [2.566x, 2.588x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.763x, 2.769x, 2.764x | 2.766x | [2.763x, 2.769x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.771x, 2.799x, 2.809x | 2.793x | [2.771x, 2.809x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | pass: pass |
| PF3 | hot | 0.972x, 0.974x, 0.964x | 0.970x | [0.964x, 0.974x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.959x, 0.979x, 0.952x | 0.963x | [0.952x, 0.979x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.455x, 2.472x, 2.449x | 2.458x | [2.449x, 2.472x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF4 | streaming | 2.441x, 2.463x, 2.447x | 2.451x | [2.441x, 2.463x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF5 | hot | 7.688x, 7.638x, 7.610x | 7.645x | [7.610x, 7.688x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 7.425x, 7.426x, 7.553x | 7.467x | [7.425x, 7.553x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | hot | 3.308x, 3.329x, 3.339x | 3.325x | [3.308x, 3.339x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 3.157x, 3.142x, 3.134x | 3.144x | [3.134x, 3.157x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.747x | 2.742x–2.755x | 4.137x | no | yes | fail |
| streaming | 2.713x | 2.704x–2.723x | 4.089x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF2 streaming (2.793x, CI lower 2.771x), PF4 hot (2.458x, CI lower 2.449x), PF4 streaming (2.451x, CI lower 2.441x), PF5 hot (7.645x, CI lower 7.610x), PF5 streaming (7.467x, CI lower 7.425x), PF6 hot (3.325x, CI lower 3.308x), PF6 streaming (3.144x, CI lower 3.134x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
