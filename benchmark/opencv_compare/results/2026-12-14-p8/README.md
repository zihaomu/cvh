# P8 candidate performance review

**Historical diagnostic snapshot.** The Linux Auto run stopped at a GEMM
numerical mismatch. This evidence records the pre-fix behavior and does not
qualify as the final candidate baseline. The [P8 record](../../../../doc/cvh-v0.1-p8-correctness-and-release-plan.md)
tracks the corrected revision.

## Inputs and scope

- The internal reference is [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009).
  It includes the existing Pipeline changes and precedes the compatibility fixes.
  Both platforms used clean [4d65a69](https://github.com/zihaomu/cvh/commit/4d65a69f4def51fe8f11e9710d118ef0a9963167)
  for internal comparisons. Only Apple completed all OpenCV comparisons. [Linux measurement job](https://github.com/zihaomu/cvh/actions/runs/49237389520).
- OpenCV core and imgproc used [d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
  The Apple checkout recorded a local change to `.gitignore`. The Linux
  checkout contained the untracked build directory. Its tracked source digest
  matches the pinned index. Both dirty flags are retained. OpenCV build options differ between hosts. Compare each
  pair on its own host.
- [Apple M5 environment](apple-m5/environment.txt) · [Linux x86-64 environment](linux-x86-64/environment.txt).
  Release, one thread, fixed cases and sampling per suite. See the
  [runner instructions](../../../readme.md) and [measurement script](../../../../scripts/measure_candidate.sh).
- [Platform CI](https://github.com/zihaomu/cvh/actions/runs/49238923201) ran on
  `cb55840`. Its only product delta from `4d65a69` gave the C4 lane mask static
  storage for MSVC. AppleClang produced byte-identical assembly for the Resize
  smoke test on each of arm64 and x86-64 before and after this change.
  The subsequent precision fix changed benchmark output and the runner only.
  These are candidate measurements. Any further product change needs review.

## Product Auto and forced dispatch

Each completed Apple full comparison has 369 supported rows and one unsupported BGR-to-NV12
encoder with no equivalent single call upstream. Each row records the algorithm,
dispatch and observed ISA separately. The CSV retains the post-timing probe.
This can be a checksum, scalar result or size. Full-output differential tests
are the numerical acceptance check.

Geometric means use OpenCV time divided by cvh time. A ratio above 1 favors
cvh. Each timed row uses the minimum of five repeats of ten iterations after
two warmups. These snapshots do not establish run-to-run stability.

| Host | Auto | Forced UI | Forced scalar | Direct ISA observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8446](../2026-12-14-p8-apple-m5-opencv-upstream-performance.en.md) | [0.7356](apple-m5/ui.en.md) | [0.2597](apple-m5/scalar.en.md) | 47 NEON including all 10 GEMM, 322 unknown |

Neither forced mode reported a direct NEON or AVX2 path. An unknown ISA
does not prove scalar execution. Use the dispatch and kernel route columns to
identify UI kernels and fallbacks. The comparison metadata omits hostnames
and normalizes local paths. Its SHA-256 covers the archived LF CSV.

## Internal regressions

Both suites ran three independent baseline and candidate pairs in AB, BA, AB
order. Each used the stable profile, two warmups, 20 iterations and five
repeats. No case was added or lost. Counts in the three session columns come
from the original 8% regression gate. The last column helps prioritize
investigation. It does not override any failed session.

| Host | Suite | Cases | 1 | 2 | 3 | Over 8% in all three |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Apple M5 | Core | 716 | 36 | 58 | 145 | 5 |
| Apple M5 | Imgproc | 204 | 12 | 12 | 4 | 0 |
| Linux x86-64 | Core | 716 | 39 | 51 | 30 | 14 |
| Linux x86-64 | Imgproc | 204 | 6 | 7 | 8 | 5 |

The [Apple](apple-m5/internal-three-sessions.csv) and
[Linux](linux-x86-64/internal-three-sessions.csv) summaries record median
baseline and candidate times in ms, median paired candidate/baseline ratio,
threshold crossings and checksum changes. The [Apple raw pairs](apple-m5/internal/)
and [Linux raw pairs](linux-x86-64/internal/) retain all original timings,
checksums, per-run reports and gate summaries.

### Apple M5

- Six two-plane NV12/NV21 rows and the 640×480 C4 0.75× Linear row changed
  checksum in all three runs. The decoder now uses the reference limited-range
  coefficients. C4 uses the reference Q7 weights and two rounding steps.
  These numerical changes are covered by the [upstream differential suite](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp).
  No Core checksum changed.
- A first C4 implementation took 0.914769 ms against 0.443775 ms in a diagnostic
  run. It was replaced with packed independent channel arithmetic. The three-pair
  median for that case went from 0.415123 to 0.310273 ms.
- Four reshape cases added 6–8 ns and the 32×32 U8 vertical concatenation
  added 10 ns. Both copy Mat headers. Reshape changes the view and clears its
  inherited extent. Vertical concatenation takes two shallow copies for alias
  handling before copying pixels.
- A [separate diagnostic](apple-m5/mat-cost/) isolated the cost of retaining
  parent information. It used the existing reshape and 32×32 U8 vconcat case
  bodies, AppleClang C++17 `-O3 -DNDEBUG -arch arm64`, one thread, 100 warmups,
  20,000 iterations and 15 repeats. The control used the candidate headers
  with only `core/detail/mat_impl.hpp` taken from `5aded64`. Across AB, BA, AB
  the difference of medians was 6–10 ns for reshape and 2 ns for vconcat.
  All diagnostic checksums matched. This accounts for the reshape cost and
  only part of the vconcat gap. The control lacks the ROI fix and was never
  used as a product candidate.

### Linux x86-64

All three pairs exceeded 8% for seven reshape cases, three release/create
cases, two FP32 absolute differences, two patchNaNs and five resizes. The six
two-plane decoder rows and 0.75× U8 C3 resize changed checksums in every
session. The reference x86 C3 path uses Q11 interpolation. The four F32
nearest cases retained their checksums. All failed gate entries remain in the
raw reports.

The subsequent full Auto comparison stopped at square_512, standard NN GEMM.
With seeds 0xB101 and 0xB202 the flat index 27245 corresponds to row 53,
column 109. The reference value was −0.466796875 and the single FP32 sum gave
−0.46533966, exceeding the frozen 0.001 absolute plus 0.0001 relative tolerance.
The [regression test](../../../../test/core/internal/gemm_isa_dispatch_test.cpp)
preserves the failing dot product. The runner produced no complete Linux Auto,
forced or Pipeline report for this revision.

## Pipeline

The [Apple report](apple-m5/pipeline.en.md) compares equivalent interpolation,
output layout and Exact division. It uses the same PF1–PF6 matrix, independent scalar checks, three sessions,
20 warmups, 50 frames per sample and 15 samples. Hot reuses the buffers.
Streaming rotates through a 64 MiB ring. The report links timing to the
specific binary, source state, dispatch and upstream build.

| Host | Rows above 3% CV | Hot predicates passing | Streaming predicates passing |
| --- | ---: | --- | --- |
| Apple M5 | 56/144 | PF5 | PF2 |

The initial [Apple sessions](apple-m5/rejected-rounding/) at `4d65a69` failed
the paired timing check. Six decimal places could not reproduce PF3/hot's
reported speedup of 0.983696 from the saved samples (0.983688). New Apple
sessions on `a2b3426` serialize doubles at round-trip precision. No tolerance
or stability criterion changed.

See the [Apple aggregate CSV](apple-m5/pipeline-aggregate.csv).
The session metadata preserves the original command paths. For replay,
copy the three session CSV and matching metadata files to the
relative output directory named in their metadata, then invoke
[the aggregator](../../../../scripts/report_pipeline_proof.py) with those three CSVs.
Keep rejected inputs separate.

## Cost of the model input example on Apple M5

[Three local samples per configuration](apple-m5/model-input-cost.csv) used
[model_input.cpp](../../../../examples/model_input.cpp) with AppleClang 21,
C++17, `-O3 -DNDEBUG`, the two public include directories and only
`CVH_ENABLE_OPTIMIZATION` varied. The table gives median compile plus link
wall time and process peak resident size from macOS `/usr/bin/time -l`.
No stripped binary or precompiled header was used.

| Optimization | Compile + link | Executable bytes | Peak RSS bytes |
| --- | ---: | ---: | ---: |
| On | 1.09 s | 188,360 | 2,949,120 |
| Off | 0.94 s | 170,952 | 2,916,352 |

For a 640×480 NV12 frame letterboxed to a 224×224 RGB float NCHW tensor,
the caller owns 460,800 input bytes and 602,112 output bytes. Prepared tables
take 4,704 bytes. The 16-byte plan handle excludes its heap storage.
The reported temporary workspace is zero bytes. RSS includes the process
and runtime, so it cannot be inferred by adding these buffer sizes.
