# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 89 of 144 implementation rows exceeded it.
- Thread CPU time was recorded for 144 implementation rows. Of 89 with high elapsed-time CV, 4 had thread CPU CV at or below 3%. Only elapsed time for fused Auto and OpenCV determines each session's stability.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-isolated/pipeline-1.csv`; `sha256:d05c21edc5dc19742dd87b357fb64eda0afaf5525046ac534a871b98f4270969`
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-isolated/pipeline-2.csv`; `sha256:ecfcd17dec62c369217591730367186686653948e1cb3ec2cf3938b8c2f8f950`
  - `benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-isolated/pipeline-3.csv`; `sha256:40153fd232909881efa3c670457ff26e47a247147b3dd16b1961d21a18f33512`

## Source and build identity

- cvh: `fd29f29a7b5e712da41b11998f8526cabfcc46c6`; dirty=`false`; source state `sha256:e427ef17a25e76e4bec14c2a7469e857e9045036ca15bf39b9d82c2025f1bb07`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:b84c483c4c05510d134644a92de61dd897ccf6ffca9e036035c62014b5fdfbca`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-isolated/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-isolated/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-22-p8-layout/apple-m5/pipeline-isolated/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.566x, 2.550x, 2.536x | 2.550x | [2.536x, 2.566x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.564x, 2.587x, 2.582x | 2.578x | [2.564x, 2.587x] | 2/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.680x, 2.726x, 2.703x | 2.703x | [2.680x, 2.726x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.804x, 2.823x, 2.725x | 2.783x | [2.725x, 2.823x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.913x, 2.005x, 1.980x | 1.965x | [1.913x, 2.005x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF3 | streaming | 1.856x, 1.871x, 1.890x | 1.872x | [1.856x, 1.890x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.447x, 2.565x, 2.134x | 2.375x | [2.134x, 2.565x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.461x, 2.465x, 2.392x | 2.439x | [2.392x, 2.465x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.540x, 7.597x, 7.555x | 7.564x | [7.540x, 7.597x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.638x, 7.559x, 7.558x | 7.585x | [7.558x, 7.638x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.963x, 8.832x, 8.853x | 8.883x | [8.832x, 8.963x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.691x, 7.148x, 7.159x | 7.328x | [7.148x, 7.691x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.596x | 3.531x–3.659x | 5.415x | no | yes | fail |
| streaming | 3.495x | 3.462x–3.528x | 5.232x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- No exact predicate passes every frozen speed, confidence, and stability gate.
- An edge-device claim requires measurements on two ARM Linux devices.
