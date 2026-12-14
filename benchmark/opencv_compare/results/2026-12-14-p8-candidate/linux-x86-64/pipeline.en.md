# cvh Pipeline stable performance proof

Evidence class: **formal**; metadata gate: **pass**.

Status: device-bound evidence; no PF1-PF6 family or L4 claim is authorized.

## Method

- Sessions: 1, 2, 3; threads 1; release; warmup 20; 50 frames/sample; 15 samples.
- Cache modes: hot and a 64 MiB input/output ring streaming mode.
- Each CSV passed the independent scalar-oracle validation before timing.
- Stability gate: CV <= 3%; 1 of 144 implementation rows exceeded it.
- Metadata gate: pass; declarations are complete and consistent across source, toolchain, OpenCV build and CMake identity.
- Inputs:
  - `build-evidence/pipeline-1.csv`; `sha256:f93a3382cc5af314df9b0cbfb005719641d94e491c62b7b4d298661a977d0891`
  - `build-evidence/pipeline-2.csv`; `sha256:70dd407d07c2d71770478cb059c75791046f46615f95cea81cef7a3d0136d7e4`
  - `build-evidence/pipeline-3.csv`; `sha256:cdc54989bb79cb8a3f1b37b5b11babed44216b9b6315f276c7966300ae283310`

## Source and build identity

- cvh: `0216f4aed61afcd2b6c7b47224366728bbe15a59`; dirty=`false`; source state `sha256:d838a11eb0034c36e846a80452ff7c7b1b8773fbfc5573e7034f04037417327c`.
- OpenCV: `d48bf69f65444a13f8a34b8982b083c1b78fa0e8`; dirty=`true`; source `opencv/opencv` (sha256:449c9442dd73843008db220b05b9b3d6a1fcd91c7d93d971b1667850e359ea53); build `build-slim` (sha256:d2729ba2d05fdcd9154392ef86f1e7b65fee765284f76c22db6717a5915ef340); version `4.14.0-pre`.
- Host: `AMD EPYC 7763 64-Core Processor`, `linux/x86_64`; compiler `gcc 15.2.0`.
- CMake: `Release CVH_ENABLE_OPTIMIZATION=ON CVH_BUILD_BENCHMARKS=ON CVH_ENABLE_OPENCV_COMPARE=ON CVH_BUILD_TESTS=OFF`.
- Manifest: `sha256:c315cb89b788ef78d933e9105ffd726029a4a1f3dfa22f2cb605b2acf80d1f01`; benchmark binary: `sha256:86bf2a20f883786effa91827269b77ee97ea4da15c27cbf022d895a7c77ae26b`.
- Commands:
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 1 --ring-mib 64 --output build-evidence/pipeline-1.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 2 --ring-mib 64 --output build-evidence/pipeline-2.csv`
  - `build-perf-candidate/cvh_benchmark_pipeline_compare --profile stable --cache-mode both --warmup 20 --iters 50 --repeats 15 --threads 1 --session 3 --ring-mib 64 --output build-evidence/pipeline-3.csv`
- Markdown paths are repository-relative for portability; exact absolute paths remain in the raw session metadata.

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Kernel | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PF1 | hot | 0.338x, 0.336x, 0.336x | 0.337x | [0.336x, 0.338x] | 2/3 | packed-f32-scalar | scalar/scalar | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.358x, 0.356x, 0.355x | 0.356x | [0.355x, 0.358x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.374x, 0.370x, 0.369x | 0.371x | [0.369x, 0.374x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.394x, 0.394x, 0.394x | 0.394x | [0.394x, 0.394x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.411x, 0.406x, 0.403x | 0.407x | [0.403x, 0.411x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.461x, 0.458x, 0.458x | 0.459x | [0.458x, 0.461x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 0.366x, 0.361x, 0.372x | 0.366x | [0.361x, 0.372x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.371x, 0.366x, 0.362x | 0.366x | [0.362x, 0.371x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 1.307x, 3.012x, 3.005x | 2.279x | [1.307x, 3.012x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF5 | streaming | 2.212x, 2.213x, 2.200x | 2.208x | [2.200x, 2.213x] | 3/3 | packed-f32-scalar | scalar/scalar | pass: pass |
| PF6 | hot | 0.604x, 0.693x, 0.711x | 0.667x | [0.604x, 0.711x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF6 | streaming | 0.704x, 0.708x, 0.691x | 0.701x | [0.691x, 0.708x] | 3/3 | packed-f32-scalar | scalar/scalar | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.552x | 0.497x–0.584x | 1.795x | no | no | fail |
| streaming | 0.576x | 0.573x–0.578x | 1.773x | yes | no | fail |

## Structural evidence

- L1 fused structure gate: pass; all fused rows report one execution group, zero full-frame intermediates, zero workspace bytes, and zero planned allocations/run.
- OpenCV explicit temporary storage range: 301,056–7,372,800 bytes, excluding caller-owned output.

## Decision

- L1 is supported on this build. L2 remains supported for fusion over the cvh staged chain, subject to each row's stability marker.
- The PF1-PF6 family does not meet the OpenCV gate. PF1-PF4 Linear predicates are materially slower than the optimized OpenCV chain.
- Exact device-bound predicates passing all frozen gates: PF5 hot (2.279x, CI lower 1.307x), PF5 streaming (2.208x, CI lower 2.200x). This does not authorize a family or edge-device claim.
- PF6 is near parity in hot mode and slower in streaming mode. No edge-device claim is permitted without two ARM Linux devices.
