# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 61 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-followup-evidence/pipeline-1.csv`; `sha256:b7d7f17a53094ef22b6a9dd7ed3593c5d171c6a9931e866f546c0976ec43e9c0`
  - `build-p8-followup-evidence/pipeline-2.csv`; `sha256:faf999bef04cfe830a38b62e984ac1a190bbe3f08c411f413e76e1c45544daef`
  - `build-p8-followup-evidence/pipeline-3.csv`; `sha256:3c863deb7ee265e2761f4a93a10e009b75632838e864ea92258f305cc41c68bf`

## Source and build identity

- cvh: `c2217983b3d0bb724c6e6e0c0d68adae7287ce6e`; dirty=`false`; source state `sha256:48d97d02e872edad29306ef1bda7fb1477c2155f2df525ab05d296d250f14921`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:7c7dd42d4e92c374648a36e53df89a283af0a16b8b5a3e88b5894ccd648aa717`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-followup-evidence/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-followup-evidence/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-followup-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.624x, 2.726x, 2.737x | 2.695x | [2.624x, 2.737x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.614x, 2.597x, 2.553x | 2.588x | [2.553x, 2.614x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.894x, 2.774x, 2.785x | 2.817x | [2.774x, 2.894x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.915x, 2.819x, 2.829x | 2.854x | [2.819x, 2.915x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.999x, 0.976x, 0.981x | 0.985x | [0.976x, 0.999x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.983x, 0.959x, 0.961x | 0.967x | [0.959x, 0.983x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.525x, 2.455x, 2.492x | 2.490x | [2.455x, 2.525x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.518x, 2.472x, 2.519x | 2.503x | [2.472x, 2.519x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF5 | hot | 7.640x, 7.601x, 7.927x | 7.722x | [7.601x, 7.927x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.801x, 7.676x, 7.716x | 7.731x | [7.676x, 7.801x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | hot | 3.394x, 3.332x, 3.359x | 3.362x | [3.332x, 3.394x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 3.222x, 3.187x, 3.254x | 3.221x | [3.187x, 3.254x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.802x | 2.777x–2.814x | 4.184x | no | yes | fail |
| streaming | 2.763x | 2.742x–2.792x | 4.141x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF4 streaming (2.503x, CI lower 2.472x), PF5 streaming (7.731x, CI lower 7.676x), PF6 streaming (3.221x, CI lower 3.187x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
