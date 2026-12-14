# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 43 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-gemm-evidence/pipeline-1.csv`; `sha256:6b25d0c33a261ca4271064a3e660576ae628605081a6f97dab79986e73586540`
  - `build-p8-gemm-evidence/pipeline-2.csv`; `sha256:f2e98f3de1e1079b386dd1a306f37b1296ebdc57ceb73e94b1da18445ec20c84`
  - `build-p8-gemm-evidence/pipeline-3.csv`; `sha256:e7406b1aa94b190493002ce0333baed1aedd4f8f70b3e5b98d238c685ef2b76a`

## Source and build identity

- cvh: `0216f4aed61afcd2b6c7b47224366728bbe15a59`; dirty=`false`; source state `sha256:d838a11eb0034c36e846a80452ff7c7b1b8773fbfc5573e7034f04037417327c`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:22665581ff99423a2b7a5a795286511164a135584789c4b5538703aafd499591`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-gemm-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-gemm-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-gemm-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.614x, 2.692x, 2.569x | 2.625x | [2.569x, 2.692x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.595x, 2.702x, 2.615x | 2.637x | [2.595x, 2.702x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.782x, 2.875x, 2.800x | 2.819x | [2.782x, 2.875x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.881x, 2.912x, 2.817x | 2.869x | [2.817x, 2.912x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.998x, 1.014x, 0.986x | 0.999x | [0.986x, 1.014x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.984x, 1.001x, 0.970x | 0.985x | [0.970x, 1.001x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.463x, 2.568x, 2.481x | 2.504x | [2.463x, 2.568x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.497x, 2.519x, 2.466x | 2.494x | [2.466x, 2.519x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.760x, 7.773x, 7.660x | 7.731x | [7.660x, 7.773x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.698x, 7.818x, 7.697x | 7.737x | [7.697x, 7.818x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.451x, 3.419x, 3.416x | 3.428x | [3.416x, 3.451x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.244x, 3.193x, 3.154x | 3.197x | [3.154x, 3.244x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.808x | 2.779x–2.850x | 4.146x | no | yes | fail |
| streaming | 2.778x | 2.745x–2.813x | 4.065x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF6 streaming (3.197x, CI lower 3.154x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
