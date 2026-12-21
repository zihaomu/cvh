# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 106 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-overlap/pipeline-1.csv`; `sha256:a6b51d7bb4f965b5b857c6712f440183ff62d743a0bdac3a3b53648541c0fdc3`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-overlap/pipeline-2.csv`; `sha256:c4faf1ef8cc2a36291ecf9b4265f4528d408cac358b312b4d538f37a91a0d3d5`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-overlap/pipeline-3.csv`; `sha256:48f33755719486e47d37804e30023bc87db8e6558011c7a25c3842f2844f6c29`

## Source and build identity

- cvh: `dd9233a476e5d4eb3b17660e31b12efd84058ebf`; dirty=`false`; source state `sha256:4a6856a5ba3349fd8397dbd7a7d34e24d569633f26b7055835c4337b7b83697b`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:62830ee8fc77af0d642318b50d10677905d99f9b8400a8849603e6093a282ec8); build `build-slim` (sha256:bc732033ca0a6edb24ee23d95bbed53e46da50b3973f73d209989685cbe0f637); version `4.14.0-pre`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:eddbc3980249f64a2334e95d8d60acbd83a337557bba79f17909ae7f6909e81a`.
- Commands:
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-overlap/pipeline-1.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-overlap/pipeline-2.csv`
  - `build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/apple-m5/pipeline-overlap/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.600x, 2.630x, 2.600x | 2.610x | [2.600x, 2.630x] | 0/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF1 | streaming | 2.601x, 2.584x, 2.638x | 2.608x | [2.584x, 2.638x] | 1/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF2 | hot | 2.868x, 2.752x, 2.802x | 2.807x | [2.752x, 2.868x] | 0/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF2 | streaming | 2.789x, 2.739x, 2.821x | 2.783x | [2.739x, 2.821x] | 1/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: CV gate |
| PF3 | hot | 1.937x, 1.929x, 1.943x | 1.936x | [1.929x, 1.943x] | 1/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF3 | streaming | 1.898x, 1.899x, 1.888x | 1.895x | [1.888x, 1.899x] | 0/3 | packed-f32-linear-nchw-neon-channels | neon/neon | fail: CV gate |
| PF4 | hot | 2.499x, 2.512x, 2.521x | 2.510x | [2.499x, 2.521x] | 0/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF4 | streaming | 2.493x, 2.478x, 2.516x | 2.496x | [2.478x, 2.516x] | 1/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: CV gate |
| PF5 | hot | 7.604x, 7.637x, 7.779x | 7.673x | [7.604x, 7.779x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF5 | streaming | 7.556x, 7.616x, 7.743x | 7.638x | [7.556x, 7.743x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 8.697x, 8.977x, 8.888x | 8.853x | [8.697x, 8.977x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | streaming | 7.274x, 7.346x, 7.487x | 7.368x | [7.274x, 7.487x] | 0/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 3.664x | 3.656x–3.676x | 5.435x | no | yes | fail |
| streaming | 3.529x | 3.508x–3.564x | 5.247x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot failed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- No exact predicate passes every frozen speed, confidence, and stability gate.
- An edge-device claim requires measurements on two ARM Linux devices.
