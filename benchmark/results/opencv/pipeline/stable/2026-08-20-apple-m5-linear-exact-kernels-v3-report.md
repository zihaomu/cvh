# cvh Pipeline Apple M5 Linear exact-kernel final evidence (metadata-validated)

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 3 of 144 implementation rows exceeded it.
- Metadata gate: pass; all sessions use the same source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v2-session-1.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v2-session-2.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v2-session-3.csv`

## Source and build identity

- cvh: `8d2cb98bfbbffd1c2962943b5b362318bc4c0974`; dirty=`true`; source state `sha256:6903476e199ef5bf4ed8270c1b8ce69762639a39582a261225681ec90d521289`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true:.gitignore`; source `../opencv`; build `../opencv/build-slim`.
- Host: `Apple M5`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `CMAKE_BUILD_TYPE=Release;CVH_ENABLE_OPTIMIZATION=ON;CVH_BUILD_BENCHMARKS=ON;CVH_ENABLE_OPENCV_COMPARE=ON;OpenCV_DIR=../opencv/build-slim`.
- Commands:
  - `./build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 1 --output benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v2-session-1.csv`
  - `./build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 2 --output benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v2-session-2.csv`
  - `./build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 3 --output benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v2-session-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.806x, 0.807x, 0.806x | 0.806x | [0.806x, 0.807x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.807x, 0.806x, 0.807x | 0.806x | [0.806x, 0.807x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.913x, 0.908x, 0.910x | 0.910x | [0.908x, 0.913x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: median < 1.20x; CI lower < 1.10x |
| PF2 | streaming | 0.920x, 0.918x, 0.921x | 0.920x | [0.918x, 0.921x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 0.313x, 0.313x, 0.312x | 0.313x | [0.312x, 0.313x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.317x, 0.331x, 0.322x | 0.323x | [0.317x, 0.331x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.882x, 0.884x, 0.884x | 0.883x | [0.882x, 0.884x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.881x, 0.881x, 0.882x | 0.881x | [0.881x, 0.882x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 2.692x, 2.693x, 2.690x | 2.692x | [2.690x, 2.693x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 2.631x, 2.649x, 2.644x | 2.641x | [2.631x, 2.649x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF6 | hot | 0.997x, 0.995x, 0.997x | 0.996x | [0.995x, 0.997x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 0.911x, 0.911x, 0.912x | 0.911x | [0.911x, 0.912x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: median < 1.20x; CI lower < 1.10x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.903x | 0.903x–0.904x | 4.140x | yes | no | fail |
| streaming | 0.894x | 0.890x–0.897x | 4.031x | yes | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (2.692x, CI lower 2.690x), PF5 streaming (2.641x, CI lower 2.631x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
