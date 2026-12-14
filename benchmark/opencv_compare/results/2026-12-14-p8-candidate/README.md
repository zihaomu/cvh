# P8 candidate performance review

The candidate corrects Resize, ROI sampling and limited-range YUV decoding.
The corrected 512-square GEMM passes the upstream numerical check. Internal
regressions remain. The data do not establish an
overall speed advantage over OpenCV or a Pipeline family speedup.

## Inputs and scope

- The internal reference is [5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009).
  It includes the existing Pipeline changes and precedes the compatibility fixes.
  Both platforms used clean [0216f4a](https://github.com/zihaomu/cvh/commit/0216f4aed61afcd2b6c7b47224366728bbe15a59)
  for internal, OpenCV and Pipeline measurements. [Linux measurement job](https://github.com/zihaomu/cvh/actions/runs/49241549591).
- OpenCV core and imgproc used [d48bf69](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
  The Apple checkout recorded a local change to `.gitignore`. The Linux checkout had
  the untracked build directory inside the reference tree. The tracked Linux
  source state matches the pinned Git index digest. Both dirty flags are retained. OpenCV build options differ between hosts. Compare each
  pair on its own host.
- [Apple M5 environment](apple-m5/environment.txt) · [Linux x86-64 environment](linux-x86-64/environment.txt).
  Release, one thread, fixed cases and sampling per suite. See the
  [runner instructions](../../../readme.md) and [measurement script](../../../../scripts/measure_candidate.sh).
- [Platform CI](https://github.com/zihaomu/cvh/actions/runs/49241556080)
  verifies the same commit. The [pre-fix report](../2026-12-14-p8/README.md)
  preserves the x86 GEMM failure and the earlier Pipeline precision issue.
  The new run retains all cases and the original numerical and stability gates.
  There is no release tag associated with these results.

## Product Auto and forced dispatch

Each full comparison has 369 supported rows and one unsupported BGR-to-NV12
encoder with no equivalent single call upstream. Each row records the algorithm,
dispatch and observed ISA separately. The CSV retains the post-timing probe.
This can be a checksum, scalar result or size. Full-output differential tests
are the numerical acceptance check.

Geometric means use OpenCV time divided by cvh time. A ratio above 1 favors
cvh. Each timed row uses the minimum of five repeats of ten iterations after
two warmups, subject to the existing GEMM work cap. The 512-square product
runs one iteration after one warmup. These snapshots do not establish run-to-run stability.

| Host | Auto | Forced UI | Forced scalar | Direct ISA observed in Auto |
| --- | ---: | ---: | ---: | --- |
| Apple M5 | [0.8455](../2026-12-14-p8-candidate-apple-m5-opencv-upstream-performance.en.md) | [0.7397](apple-m5/ui.en.md) | [0.2596](apple-m5/scalar.en.md) | 47 NEON including all 10 GEMM, 322 unknown |
| Linux AMD EPYC 7763 | [0.7154](../2026-12-14-p8-candidate-linux-x86-64-opencv-upstream-performance.en.md) | [0.7187](linux-x86-64/ui.en.md) | [0.2119](linux-x86-64/scalar.en.md) | 10 AVX2 GEMM, 359 unknown |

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
| Apple M5 | Core | 716 | 73 | 66 | 42 | 3 |
| Apple M5 | Imgproc | 204 | 4 | 28 | 7 | 0 |
| Linux x86-64 | Core | 716 | 65 | 141 | 68 | 32 |
| Linux x86-64 | Imgproc | 204 | 10 | 9 | 6 | 5 |

The [Apple](apple-m5/internal-three-sessions.csv) and
[Linux](linux-x86-64/internal-three-sessions.csv) summaries record median
baseline and candidate times in ms, median paired candidate/baseline ratio,
threshold crossings and checksum changes. The [Apple raw pairs](apple-m5/internal/)
and [Linux raw pairs](linux-x86-64/internal/) retain all original timings,
checksums, per-run reports and gate summaries.

### Apple M5

- Three Mat reshape rows exceeded 8% in every pair. Median times increased
  from 44 to 50 ns on U8 C3 640×480 and F32 C1 at 640×480 and 1920×1080.
  The [isolated Mat comparison](../2026-12-14-p8/README.md) measured 6–10 ns
  for retaining the root extent on shallow copies and clearing it on reshape.
  No Core checksums changed. The earlier 32×32 vconcat result did not cross
  the threshold in all three new pairs.
- No Imgproc row exceeded 8% in all three pairs. The six two-plane decoder
  checksums changed with the BT.601 coefficient fix. The 0.75× U8 C4 Linear
  checksum changed with the reference Q7 coordinate and rounding rule.
  The median time for this 640×480 case went from 0.421594 to 0.320267 ms.
  [Upstream tests](../../../../test/opencv_contract/opencv_contract_smoke_test.cpp)
  check the resulting pixels.

### Linux x86-64

- The 32 recurring Core regressions comprise 21 normalize, four reshape,
  three release/create, two alternate-shape creation, one broadcast and one
  findNonZero row. The Mat lifetime operations now maintain and invalidate
  root extents. One substantial increase was in 1920×1080 U8 C3
  L1 normalize on one thread, from 39.969 to 43.894 ms. The normalize rows
  have unchanged checksums. Their cause is unresolved. They measure Core
  array normalization, a different operation from preprocessing a model input.
- Five Imgproc rows crossed the line in every pair. The new Q11 U8 C3 Linear
  route at 0.75× matches the x86 reference and changes the checksum. Its median
  time increased from 1.533 to 1.847 ms. Three F32 nearest-neighbor rows
  and Gaussian precomputation for pyrDown kept their checksums. Nearest
  now handles explicit scales and wider index arithmetic. The observed
  increases still require isolation, especially the unchanged exact-nearest
  mapping. The six two-plane decoder checksums changed for the same reason
  as on ARM.
- Only two Core checksums changed. Both measure 32×512 by 512×64 FP32 NN
  GEMM. Splitting the reduction into panels of 64 changes rounding and
  resolves the separate square_512 failure. The end-to-end skinny case crossed
  the time gate twice, with paired median ratio 1.102. The packed case never
  crossed it. All ten GEMM cases passed the full OpenCV comparison in each mode.
- The hosted AMD EPYC 7763 differs from the earlier 9V74 runner. All three
  baseline/candidate pairs in this table ran on the same instance. Do not
  interpret cross-runner differences as a patch effect.

The internal gates remain failed. Before a release decision, isolate U8
normalize and F32 resize first, then evaluate the smaller lifetime and
precomputation costs. Retain the corrected numerical behavior throughout.

## Pipeline

The [Apple report](apple-m5/pipeline.en.md) and [Linux report](linux-x86-64/pipeline.en.md)
compare equivalent interpolation, output layout and Exact division. Both
use the same PF1–PF6 matrix, independent scalar checks, three sessions,
20 warmups, 50 frames per sample and 15 samples. Hot reuses the buffers.
Streaming rotates through a 64 MiB ring. Each report links timing to the
specific binary, source state, dispatch and upstream build.

| Host | Rows above 3% CV | Hot predicates passing | Streaming predicates passing |
| --- | ---: | --- | --- |
| Apple M5 | 43/144 | None | PF6 |
| Linux x86-64 | 1/144 | PF5 | PF5 |

Each stability count covers 6 cases × 2 cache modes × 4 implementations ×
3 sessions. The predicate gate also checks the median ratio and confidence
interval. See the detailed reports for the reasons behind each failure.

See [Apple aggregate CSV](apple-m5/pipeline-aggregate.csv) and
[Linux aggregate CSV](linux-x86-64/pipeline-aggregate.csv).
The session metadata preserves the original command paths. For replay,
copy each platform's three session CSV and matching metadata files to the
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
| On | 1.10 s | 188,360 | 2,949,120 |
| Off | 0.95 s | 170,952 | 2,916,352 |

For a 640×480 NV12 frame letterboxed to a 224×224 RGB float NCHW tensor,
the caller owns 460,800 input bytes and 602,112 output bytes. Prepared tables
take 4,704 bytes. The 16-byte plan handle excludes its heap storage.
The reported temporary workspace is zero bytes. RSS includes the process
and runtime, so it cannot be inferred by adding these buffer sizes.
