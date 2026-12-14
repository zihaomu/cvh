# cvh Pipeline Apple M5 Linear exact-kernel final evidence

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 4 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v3-session-1.csv`; `sha256:110139096cc5644c8546c52caa307a0e66a52a6a073cd6a81b0ded6580e899a1`
  - `benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v3-session-2.csv`; `sha256:d00b6a36f630da69947927e58f2eebf51d1c09952bfffb26df713a149b118147`
  - `benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v3-session-3.csv`; `sha256:9c4add05f1a978ec3b596a204b30039245fed92db1f6810d6431fd4b9379d288`

## Source and build identity

- cvh: `8d2cb98bfbbffd1c2962943b5b362318bc4c0974`; dirty=`true`; source state `sha256:b5ee401fcf959ade8834b5e93c874ea7ed6c87347699e55b93089e5f922a26b5`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true:.gitignore`; source `../opencv` (sha256:323c01ebfe6573c0d877c9fdb49254b19c69770e96d60e0f2ce36a87fb5922ad); build `../opencv/build-slim` (sha256:14ab54b150b4b106a343808b78b8149bb75f88d9c4e35461b1e6fa2a4229b35a); version `4.14.0-pre`.
- Host: `Apple M5; Mac17,3; 10 cores; 16 GiB; macOS 26.4.1`, `macos/aarch64`; compiler `clang 21.0.0 (clang-2100.0.123.102)`.
- CMake: `CMAKE_BUILD_TYPE=Release;CVH_ENABLE_OPTIMIZATION=ON;CVH_BUILD_BENCHMARKS=ON;CVH_ENABLE_OPENCV_COMPARE=ON;OpenCV_DIR=../opencv/build-slim`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:fef7ec08ab187704309f138f23c65ab7f6651bd1012b0a7cafde6a1de19fae92`.
- Commands:
  - `./build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 1 --output benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v3-session-1.csv`
  - `./build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 2 --output benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v3-session-2.csv`
  - `./build-core-mat-neon-compare/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 3 --output benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v3-session-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.808x, 0.806x, 0.806x | 0.807x | [0.806x, 0.808x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.808x, 0.808x, 0.808x | 0.808x | [0.808x, 0.808x] | 3/3 | packed-f32-linear-x2-nchw-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.909x, 0.904x, 0.911x | 0.908x | [0.904x, 0.911x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: median < 1.20x; CI lower < 1.10x |
| PF2 | streaming | 0.920x, 0.919x, 0.918x | 0.919x | [0.918x, 0.920x] | 3/3 | packed-f32-linear-x3-nchw-neon-tbl3 | neon/neon | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 0.314x, 0.314x, 0.313x | 0.314x | [0.313x, 0.314x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.319x, 0.321x, 0.318x | 0.319x | [0.318x, 0.321x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.883x, 0.883x, 0.884x | 0.883x | [0.883x, 0.884x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.883x, 0.884x, 0.884x | 0.884x | [0.883x, 0.884x] | 3/3 | packed-f32-linear-x2-nhwc-neon-ld3-uaddlp | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 2.716x, 2.686x, 2.691x | 2.698x | [2.686x, 2.716x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | pass: pass |
| PF5 | streaming | 2.701x, 2.672x, 2.677x | 2.683x | [2.672x, 2.701x] | 2/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: CV gate |
| PF6 | hot | 1.001x, 0.990x, 0.989x | 0.993x | [0.989x, 1.001x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 0.928x, 0.918x, 0.919x | 0.922x | [0.918x, 0.928x] | 3/3 | packed-f32-nearest-x2-nchw-neon | neon/neon | fail: median < 1.20x; CI lower < 1.10x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.903x | 0.902x–0.906x | 4.122x | yes | no | fail |
| streaming | 0.896x | 0.895x–0.898x | 4.052x | no | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (2.698x, CI lower 2.686x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
