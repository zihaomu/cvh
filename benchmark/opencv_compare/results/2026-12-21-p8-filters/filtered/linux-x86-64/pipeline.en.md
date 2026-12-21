# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 13 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/linux-x86-64/pipeline-1.csv`; `sha256:05ff46b5a9db5d9b84c3a55f469477f1b2996955fb4946699a830b62c7167427`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/linux-x86-64/pipeline-2.csv`; `sha256:fa0c7728a4fabadf88efd8ee67d556f30db2714236f429d5834c26728705d7ee`
  - `benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/linux-x86-64/pipeline-3.csv`; `sha256:0ac60c6434b1737b48574f55b3f74f4434e7be9a6c35a2420a252c1085cec6f6`

## Source and build identity

- cvh: `dd9233a476e5d4eb3b17660e31b12efd84058ebf`; dirty=`false`; source state `sha256:4a6856a5ba3349fd8397dbd7a7d34e24d569633f26b7055835c4337b7b83697b`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:3562e935947084df297b0e9f6142d8a34d8b6ec569e955b23a69b817db1a07be); version `4.14.0-pre`.
- Host: `Intel(R) Xeon(R) 6975P-C`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:be121f6f5aa1008e15a5582be1e76d6a0819615a90e1dd76e9ef3ea7ec5b2636`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/linux-x86-64/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/linux-x86-64/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output benchmark/opencv_compare/results/2026-12-21-p8-filters/filtered/linux-x86-64/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 2.487x, 2.483x, 2.492x | 2.487x | [2.483x, 2.492x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF1 | streaming | 2.722x, 2.884x, 2.639x | 2.747x | [2.639x, 2.884x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF2 | hot | 2.594x, 2.548x, 2.610x | 2.584x | [2.548x, 2.610x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF2 | streaming | 2.545x, 2.469x, 2.563x | 2.525x | [2.469x, 2.563x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF3 | hot | 2.685x, 2.597x, 2.685x | 2.655x | [2.597x, 2.685x] | 3/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | pass: pass |
| PF3 | streaming | 2.185x, 1.888x, 2.295x | 2.115x | [1.888x, 2.295x] | 0/3 | packed-f32-linear-nchw-avx2-pairs | avx2/avx2 | fail: CV gate |
| PF4 | hot | 1.403x, 1.708x, 1.714x | 1.601x | [1.403x, 1.714x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF4 | streaming | 1.531x, 1.802x, 1.675x | 1.666x | [1.531x, 1.802x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | hot | 4.395x, 4.446x, 4.314x | 4.385x | [4.314x, 4.446x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF5 | streaming | 4.503x, 4.446x, 4.326x | 4.424x | [4.326x, 4.503x] | 2/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |
| PF6 | hot | 5.205x, 5.101x, 5.429x | 5.243x | [5.101x, 5.429x] | 3/3 | packed-f32-avx2-gather | avx2/avx2 | pass: pass |
| PF6 | streaming | 4.575x, 4.501x, 4.850x | 4.640x | [4.501x, 4.850x] | 1/3 | packed-f32-avx2-gather | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 2.926x | 2.867x–2.980x | 7.647x | yes | yes | pass |
| streaming | 2.819x | 2.795x–2.859x | 6.517x | no | yes | fail |

## Structural evidence

- The L1 fused structure check passed. It requires one execution group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per run for every fused Auto row.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- In the PF1-PF6 family comparison with OpenCV, hot passed and streaming failed. The fused versus staged column measures the separate L2 comparison.
- The individual gates passed on this device for PF1 hot (2.487x, CI lower 2.483x), PF2 hot (2.584x, CI lower 2.548x), PF3 hot (2.655x, CI lower 2.597x), PF4 hot (1.601x, CI lower 1.403x), PF4 streaming (1.666x, CI lower 1.531x), PF5 hot (4.385x, CI lower 4.314x), PF6 hot (5.243x, CI lower 5.101x).
- An edge-device claim requires measurements on two ARM Linux devices.
