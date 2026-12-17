# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 63 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:ee95b7fa20d09f38a2e69b32a579d8a70033cabf890419b63193058a919b4541`
  - `build-evidence/pipeline-2.csv`; `sha256:94be55e2b9703227559bbd17495c25e4b8b15eb744e8919fadca5cea465a6bc0`
  - `build-evidence/pipeline-3.csv`; `sha256:f96afa07b7b5283aad0c554180dc66c53d03d7c64d5884943a0370d75867eaae`

## Source and build identity

- cvh: `6117e2916ea59bb0c3d639b0d9d76be572a752e2`; dirty=`false`; source state `sha256:d622b15aa2c0f3a432b8263f01a4f9e65eb89ac720775477e57d05d6cb5fa67c`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:76144f4c50caf6603e82c67006942e20ad475fc8de94df00c72672a6b1333cfb); version `4.14.0-pre`.
- Host: `AMD EPYC 9V45 96-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:d29b9025ecdd2ae5c1e650432c57332f261e11820c65e482c1f2dbbd87642635`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.278x, 0.281x, 0.288x | 0.282x | [0.278x, 0.288x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.332x, 0.334x, 0.331x | 0.333x | [0.331x, 0.334x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.319x, 0.313x, 0.317x | 0.316x | [0.313x, 0.319x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.407x, 0.412x, 0.401x | 0.407x | [0.401x, 0.412x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.382x, 0.389x, 0.389x | 0.386x | [0.382x, 0.389x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.489x, 0.499x, 0.489x | 0.493x | [0.489x, 0.499x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.331x, 0.324x, 0.345x | 0.333x | [0.324x, 0.345x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.370x, 0.385x, 0.368x | 0.374x | [0.368x, 0.385x] | 1/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 2.446x, 2.466x, 2.450x | 2.454x | [2.446x, 2.466x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate |
| PF5 | streaming | 2.410x, 2.425x, 2.415x | 2.417x | [2.410x, 2.425x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate |
| PF6 | hot | 0.822x, 0.828x, 0.833x | 0.828x | [0.822x, 0.833x] | 0/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF6 | streaming | 0.894x, 0.942x, 0.944x | 0.926x | [0.894x, 0.944x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.535x | 0.531x–0.541x | 1.840x | no | no | fail |
| streaming | 0.618x | 0.612x–0.626x | 1.791x | no | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- No exact predicate passes every frozen speed, confidence, and stability gate.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
