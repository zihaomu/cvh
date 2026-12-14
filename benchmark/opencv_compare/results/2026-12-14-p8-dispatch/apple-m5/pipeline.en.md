# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 138 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-dispatch-evidence/pipeline-1.csv`; `sha256:fa697293edc5b9d63bae02cb2b6b1015a7b9578d15cff02398695d0a219c7bfe`
  - `build-p8-dispatch-evidence/pipeline-2.csv`; `sha256:a340729fa38b46e2527f4bdefc8f405c68ef602b9914e4262f4fceece8f4ef19`
  - `build-p8-dispatch-evidence/pipeline-3.csv`; `sha256:97d78940fb7054051f29912c92fb58a63411111b1815fbe427fb5d748d56df91`

## Source and build identity

- cvh: `8bcf50bb11a296d604a317ccee4f282da9aedf37`; dirty=`false`; source state `sha256:694844f5a03881d335696664b678aa69d1cb1500b10ba1e752b96772599a12b3`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:83c20358b7e740839eee017dc05fe5b71395e60da6ac146ffa82bc0efcce201e`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-dispatch-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-dispatch-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-dispatch-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.573x, 2.471x, 2.478x | 2.507x | [2.471x, 2.573x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.547x, 2.726x, 2.560x | 2.610x | [2.547x, 2.726x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.770x, 2.796x, 2.432x | 2.661x | [2.432x, 2.796x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.946x, 3.005x, 2.727x | 2.890x | [2.727x, 3.005x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.979x, 0.955x, 0.973x | 0.969x | [0.955x, 0.979x] | 0/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.958x, 1.017x, 0.953x | 0.976x | [0.953x, 1.017x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.436x, 2.482x, 2.496x | 2.471x | [2.436x, 2.496x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.484x, 2.477x, 2.522x | 2.494x | [2.477x, 2.522x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 6.547x, 7.888x, 7.575x | 7.314x | [6.547x, 7.888x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.469x, 7.558x, 8.545x | 7.843x | [7.469x, 8.545x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.325x, 3.370x, 3.166x | 3.286x | [3.166x, 3.370x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.277x, 3.284x, 2.994x | 3.182x | [2.994x, 3.284x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.696x | 2.656x–2.753x | 4.135x | no | yes | fail |
| streaming | 2.777x | 2.747x–2.829x | 4.161x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- No exact predicate passes every frozen speed, confidence, and stability gate.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
