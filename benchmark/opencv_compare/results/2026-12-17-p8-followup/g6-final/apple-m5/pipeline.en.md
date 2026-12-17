# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 33 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-default-timer-evidence/pipeline-1.csv`; `sha256:6148e594244f2fb32781b777850a1dc9be98bc1b3c7b70481aef4b049cce4d9b`
  - `build-p8-default-timer-evidence/pipeline-2.csv`; `sha256:e685388e43fa3df5ae34e7f4528dc0008700449b7e2432a2d32d106df914e328`
  - `build-p8-default-timer-evidence/pipeline-3.csv`; `sha256:06946ae3247e54b3280336d4be8f8a7744a654de0e3795226f1154876c37cf7c`

## Source and build identity

- cvh: `6117e2916ea59bb0c3d639b0d9d76be572a752e2`; dirty=`false`; source state `sha256:d622b15aa2c0f3a432b8263f01a4f9e65eb89ac720775477e57d05d6cb5fa67c`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:7c7dd42d4e92c374648a36e53df89a283af0a16b8b5a3e88b5894ccd648aa717`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-default-timer-evidence/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-default-timer-evidence/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-default-timer-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.586x, 2.581x, 2.645x | 2.604x | [2.581x, 2.645x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.561x, 2.572x, 2.675x | 2.602x | [2.561x, 2.675x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF2 | hot | 2.800x, 2.811x, 2.887x | 2.832x | [2.800x, 2.887x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.811x, 2.787x, 2.888x | 2.828x | [2.787x, 2.888x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.991x, 0.994x, 0.981x | 0.989x | [0.981x, 0.994x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.973x, 0.967x, 0.991x | 0.977x | [0.967x, 0.991x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.499x, 2.508x, 2.560x | 2.522x | [2.499x, 2.560x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF4 | streaming | 2.481x, 2.520x, 2.523x | 2.508x | [2.481x, 2.523x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.636x, 7.657x, 7.759x | 7.684x | [7.636x, 7.759x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 7.723x, 7.370x, 7.916x | 7.667x | [7.370x, 7.916x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 3.357x, 3.342x, 3.430x | 3.376x | [3.342x, 3.430x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.219x, 3.209x, 3.295x | 3.241x | [3.209x, 3.295x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.795x | 2.778x–2.827x | 4.157x | no | yes | fail |
| streaming | 2.766x | 2.729x–2.821x | 4.116x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF1 streaming (2.602x, CI lower 2.561x), PF4 hot (2.522x, CI lower 2.499x), PF5 hot (7.684x, CI lower 7.636x), PF6 streaming (3.241x, CI lower 3.209x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
