# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 20 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-p8-recovery-evidence/pipeline-1.csv`; `sha256:cdbe750e3a9a014a43c3ea5f748188da609a21153d7f627cb6ff3e9ef82581aa`
  - `build-p8-recovery-evidence/pipeline-2.csv`; `sha256:c689ee4503dfdb6c96fa7c44438a350fb9f14e2d6d01e4e073e7f15d0afbd2cd`
  - `build-p8-recovery-evidence/pipeline-3.csv`; `sha256:ea2aa0c8db654ef36c86a829ead0a57d43bfc4e14becd4a120154b629c6d94f1`

## Source and build identity

- cvh: `554e825643dd65e246dff4d14b0035e3d7818fb9`; dirty=`false`; source state `sha256:1b8ce882804715e27781097e0d82be41e230ff37289afb0d8c0e17e5b9efab24`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:def0823e42221bd4806b69b278570848be0515ee88545ca3b0e2210159c48bc2`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-p8-recovery-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-p8-recovery-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-p8-recovery-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.566x, 2.554x, 2.567x | 2.562x | [2.554x, 2.567x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.566x, 2.559x, 2.602x | 2.576x | [2.559x, 2.602x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF2 | hot | 2.782x, 2.810x, 2.793x | 2.795x | [2.782x, 2.810x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.829x, 2.832x, 2.798x | 2.820x | [2.798x, 2.832x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 0.968x, 0.981x, 0.978x | 0.976x | [0.968x, 0.981x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.980x, 0.966x, 0.969x | 0.972x | [0.966x, 0.980x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 2.507x, 2.483x, 2.490x | 2.493x | [2.483x, 2.507x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | pass: pass |
| PF4 | streaming | 2.469x, 2.486x, 2.478x | 2.478x | [2.469x, 2.486x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.603x, 7.716x, 7.586x | 7.635x | [7.586x, 7.716x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.559x, 7.712x, 7.531x | 7.600x | [7.531x, 7.712x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | hot | 3.361x, 3.354x, 3.334x | 3.350x | [3.334x, 3.361x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 3.172x, 3.212x, 3.168x | 3.184x | [3.168x, 3.212x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.764x | 2.760x–2.771x | 4.124x | no | yes | fail |
| streaming | 2.740x | 2.733x–2.748x | 4.058x | no | yes | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF1 streaming (2.576x, CI lower 2.559x), PF4 hot (2.493x, CI lower 2.483x), PF5 streaming (7.600x, CI lower 7.531x), PF6 hot (3.350x, CI lower 3.334x), PF6 streaming (3.184x, CI lower 3.168x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
