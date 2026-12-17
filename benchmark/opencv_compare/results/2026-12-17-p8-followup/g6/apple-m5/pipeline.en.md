# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 50 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-arm-scan-evidence/pipeline-1.csv`; `sha256:1bb00e4f9cdf255b5e0eacdcdaa4d39ac71ae810c047bc5349b0d1514e70304e`
  - `build-p8-arm-scan-evidence/pipeline-2.csv`; `sha256:c4ea7abae7a116b56449ac8d81e1d59b28ea9236e8d7996218ba13a12a7648ae`
  - `build-p8-arm-scan-evidence/pipeline-3.csv`; `sha256:46e5403d4c163d78fa141ed9e72341da59678170c3e8a2f607e4beb8110b52bb`

## Source and build identity

- cvh: `7040e282de9bc79eeb7238676467f12172df0dcd`; dirty=`false`; source state `sha256:aa99ca0346f47e54230e1155523d8ca96bf64c40a54a0ec08ccd0907db27080d`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:7c7dd42d4e92c374648a36e53df89a283af0a16b8b5a3e88b5894ccd648aa717`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-arm-scan-evidence/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-arm-scan-evidence/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-arm-scan-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.668x, 2.797x, 2.596x | 2.685x | [2.596x, 2.797x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.582x, 2.640x, 2.598x | 2.607x | [2.582x, 2.640x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF2 | hot | 2.789x, 2.828x, 2.800x | 2.805x | [2.789x, 2.828x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 3.058x, 2.867x, 2.788x | 2.902x | [2.788x, 3.058x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.989x, 1.006x, 0.989x | 0.994x | [0.989x, 1.006x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.985x, 0.985x, 0.973x | 0.981x | [0.973x, 0.985x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.500x, 2.525x, 2.487x | 2.504x | [2.487x, 2.525x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.488x, 2.507x, 2.482x | 2.492x | [2.482x, 2.507x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF5 | hot | 7.592x, 7.687x, 7.642x | 7.640x | [7.592x, 7.687x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.630x, 7.811x, 7.859x | 7.766x | [7.630x, 7.859x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.336x, 3.448x, 3.368x | 3.384x | [3.336x, 3.448x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.217x, 3.257x, 3.194x | 3.223x | [3.194x, 3.257x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.803x | 2.778x–2.847x | 4.171x | no | yes | fail |
| streaming | 2.781x | 2.757x–2.794x | 4.123x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF1 streaming (2.607x, CI lower 2.582x), PF4 streaming (2.492x, CI lower 2.482x), PF6 streaming (3.223x, CI lower 3.194x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
