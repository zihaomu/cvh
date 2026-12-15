# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 25 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-scalar-evidence/pipeline-1.csv`; `sha256:8e56d8aee7f82deabb60436c8c025b07939aea8167a41b653ea466fa796afbb2`
  - `build-p8-scalar-evidence/pipeline-2.csv`; `sha256:388bf7e7ee0bb77818d5d11e6b10a08b77a781844b6e2a3badade7b221f7ba7b`
  - `build-p8-scalar-evidence/pipeline-3.csv`; `sha256:2a90fb7645bb9f137cf8f4a92bc9a4325ee9cafaf0c209b354905ee3ca0c5c17`

## Source and build identity

- cvh: `4e86ab19535fae4de74cd0790dcace461fdbaba6`; dirty=`false`; source state `sha256:520dd338645d1a878399bb193a1f9122e32d0bff07c071244b2bacfaf18ad2a1`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:1167ec3c9a737013f9b169c5b6ec76cde028010459aca52688460076764f6487`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-scalar-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-scalar-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-scalar-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.570x, 2.544x, 2.618x | 2.577x | [2.544x, 2.618x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.586x, 2.547x, 2.557x | 2.564x | [2.547x, 2.586x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.777x, 2.729x, 2.791x | 2.766x | [2.729x, 2.791x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | pass: pass |
| PF2 | streaming | 2.801x, 2.783x, 2.818x | 2.801x | [2.783x, 2.818x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | pass: pass |
| PF3 | hot | 0.980x, 0.977x, 0.978x | 0.978x | [0.977x, 0.980x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.960x, 0.959x, 0.961x | 0.960x | [0.959x, 0.961x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.473x, 2.472x, 2.454x | 2.466x | [2.454x, 2.473x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.463x, 2.451x, 2.426x | 2.447x | [2.426x, 2.463x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF5 | hot | 7.624x, 7.557x, 7.721x | 7.634x | [7.557x, 7.721x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.608x, 7.579x, 7.745x | 7.644x | [7.579x, 7.745x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.343x, 3.328x, 3.350x | 3.341x | [3.328x, 3.350x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 3.190x, 3.150x, 3.179x | 3.173x | [3.150x, 3.190x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.756x | 2.738x–2.772x | 4.165x | no | yes | fail |
| streaming | 2.725x | 2.712x–2.732x | 4.095x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF2 hot (2.766x, CI lower 2.729x), PF2 streaming (2.801x, CI lower 2.783x), PF4 streaming (2.447x, CI lower 2.426x), PF6 hot (3.341x, CI lower 3.328x), PF6 streaming (3.173x, CI lower 3.150x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
