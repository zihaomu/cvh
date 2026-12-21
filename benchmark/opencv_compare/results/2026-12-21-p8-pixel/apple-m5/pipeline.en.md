# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 98 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-1.csv`; `sha256:7aa01206cfabae8498791e1b777603cecfd5d453ca6c4bd583256dc8cdc89a6c`
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-2.csv`; `sha256:ca981e3e26a5027a3bc921728f9eb97ebfcc2874a06fbbad61c0e078cc23da16`
  - `benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-3.csv`; `sha256:31f054ff9dbe9fa303af7802f804552d57cfc474667a92a423760f70602ea5db`

## Source and build identity

- cvh: `a2e1c7fe95ed26b938a14174e78c277fa2411e3d`; dirty=`false`; source state `sha256:26c920424437b10f7405475b992750147a3a0ebfc6a21c35978f9110533f71b4`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:bf46544d362d34eaf539cd85ccfdc6be17a6433adf4b08d35a10c84ca9d4d2b5`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-pixel/apple-m5/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.557x, 2.618x, 2.503x | 2.559x | [2.503x, 2.618x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.528x, 2.586x, 2.400x | 2.503x | [2.400x, 2.586x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.713x, 2.795x, 2.786x | 2.764x | [2.713x, 2.795x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.764x, 2.850x, 2.782x | 2.798x | [2.764x, 2.850x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.907x, 1.905x, 1.929x | 1.914x | [1.905x, 1.929x] | 2/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF3 | streaming | 1.882x, 1.880x, 1.896x | 1.886x | [1.880x, 1.896x] | 2/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.389x, 2.416x, 2.441x | 2.415x | [2.389x, 2.441x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.428x, 2.454x, 2.430x | 2.437x | [2.428x, 2.454x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.490x, 7.543x, 7.648x | 7.560x | [7.490x, 7.648x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.514x, 7.495x, 7.547x | 7.519x | [7.495x, 7.547x] | 1/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.768x, 9.106x, 9.112x | 8.994x | [8.768x, 9.112x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 6.996x, 6.953x, 7.039x | 6.996x | [6.953x, 7.039x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.613x | 3.571x–3.637x | 5.494x | no | yes | fail |
| streaming | 3.452x | 3.432x–3.479x | 5.222x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- No exact predicate passes every frozen speed, confidence, and stability gate.
- An edge-device claim requires measurements on two ARM Linux devices.
