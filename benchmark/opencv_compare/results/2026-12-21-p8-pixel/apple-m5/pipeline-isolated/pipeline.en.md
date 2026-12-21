# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 47 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-isolated/pipeline-1.csv`; `sha256:3706f72cce6d3bf9f542ec5633a0568a0e2951c10d16a2eba86e4d687244f45d`
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-isolated/pipeline-2.csv`; `sha256:5ddd6001e5750021b29dd13434132ce383c592892a183c085fb2db9233b04f82`
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-isolated/pipeline-3.csv`; `sha256:1367138704a47485c1e3d610399650275d1cc6232d279cbb08b5b5bfcc388763`

## Source and build identity

- cvh: `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`; dirty=`false`; source state `sha256:26c920424437b10f7405475b992750147a3a0ebfc6a21c35978f9110533f71b4`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:bf46544d362d34eaf539cd85ccfdc6be17a6433adf4b08d35a10c84ca9d4d2b5`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-isolated/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-isolated/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-isolated/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.543x, 2.573x, 2.558x | 2.558x | [2.543x, 2.573x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.578x, 2.516x, 2.533x | 2.542x | [2.516x, 2.578x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.765x, 2.722x, 2.766x | 2.751x | [2.722x, 2.766x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.797x, 2.820x, 2.696x | 2.770x | [2.696x, 2.820x] | 2/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.911x, 1.929x, 1.913x | 1.918x | [1.911x, 1.929x] | 3/3 | packed-f32-linear-nchw-neon-channels | neon/neon | pass: pass |
| PF3 | streaming | 1.823x, 1.894x, 1.892x | 1.869x | [1.823x, 1.894x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.478x, 2.489x, 2.477x | 2.481x | [2.477x, 2.489x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.453x, 2.462x, 2.424x | 2.446x | [2.424x, 2.462x] | 2/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.596x, 7.666x, 7.608x | 7.623x | [7.596x, 7.666x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 7.569x, 7.705x, 7.474x | 7.582x | [7.474x, 7.705x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.863x, 8.991x, 8.795x | 8.883x | [8.795x, 8.991x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | streaming | 7.133x, 7.257x, 7.174x | 7.188x | [7.133x, 7.257x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.625x | 3.618x–3.638x | 5.481x | no | yes | fail |
| streaming | 3.473x | 3.448x–3.504x | 5.218x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF3 hot (1.918x, CI lower 1.911x), PF5 hot (7.623x, CI lower 7.596x), PF6 hot (8.883x, CI lower 8.795x).
- An edge-device claim requires measurements on two ARM Linux devices.
