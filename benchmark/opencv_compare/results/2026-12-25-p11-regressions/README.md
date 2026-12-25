# P11 regression review · 2026-12-25

**Release blocked.** These measurements compare two cvh revisions on the
same machines. The [OpenCV comparison](../README.md#current-snapshot)
answers a separate question about relative performance against upstream.

## Internal comparison

The [pre-P10 source](https://github.com/zihaomu/cvh/commit/0802c8ca2cbae2308fdacaef2e8c7e22c35b415b)
is A and the [frozen source](https://github.com/zihaomu/cvh/commit/5313fc211f292899957a362a2f67ade99303a779)
is B. Both used the Core/Mat and Imgproc harnesses from B and their own
headers. Each host ran AB, BA, AB, BA, AB, BA. The frozen gate adds three
pairs to the initial three when the first set needs further review.
Each pair includes 716 Core cases and 204 comparable Imgproc cases.
The out-of-scope cubic resize row stays in each CSV as `UNSUPPORTED`.

| Host | Core over 8% | Imgproc over 8% | Total over 8% | Invalid timings | Changed checksums |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M5](apple-m5/internal/) | 475/4,296 | 99/1,222 | 574/5,518 | 2 | 0 |
| [EPYC 9334](epyc-9334/internal/) | 184/4,296 | 113/1,224 | 297/5,520 | 0 | 0 |

The table uses exact decimal comparisons of B time against 1.08 times A
time, based on the recorded per-case median. Individual summaries retain
the historical floating-point verdict too. A zero timing invalidates a
comparison. The M5 4,096-point `IS_CONTOUR_CONVEX` baseline measured zero
in pair 3 and the candidate measured zero in pair 4. Both pairs failed.
The only internal dispatch changes were on EPYC in each of the six pairs.
U8 C3 resize, BGR-to-RGB, BGR-to-BGRA and RGB-to-RGBA changed from scalar
to AVX2. U8 BGR-to-YUV changed from scalar to the OpenCV UI path.

### Interpreting the misses

- **Core** had no header changes. Within each host, the Core executable
  instruction sections matched across revisions. M5 `otool -s __TEXT
  __text` output after the filename had SHA-256
  `ade3054f55ac1f51a92daf4f62a8545dfcd96ea5bfa5a837d98fa88595114856`.
  Linux `objcopy -O binary -j .text` output had SHA-256
  `a9a09730ce43d8f4da092ead5953eabe8432d234758e660565ef85201d5a7f7e`.
  Repeated timing misses can occur even with identical instructions.
- **M5 Imgproc** had no case with a six-pair median B/A ratio over 1.08
  among the 203 cases with six valid ratios. Three cases exceeded 1.08
  in three pairs each, namely map conversion, 5×5 Gaussian blur and 3×3
  blur. No case exceeded it in four or more pairs.
- **EPYC Imgproc** had 12 cases over 1.08 in all six pairs. These were
  F32 BGR-to-RGB (1.771×), three U8 binary thresholds (1.440–1.496×),
  five U8 C1 `pyrDown` cases (1.146–1.158×) and three U8 C1 `buildPyramid`
  cases (1.138–1.158×). F32 BGR-to-YUV and 1080p U8 threshold exceeded
  1.08 in five pairs. Review the generated code and repeat with independent
  builds before attributing all these changes to the operators.

The [additional rows](epyc-9334/p10-spot-check.csv) from the
[December 24 paired comparisons](epyc-9334/p10-spot-check.meta.json)
locate the clearest EPYC slowdown. F32 BGR-to-RGB at 640×480 went from
1.002× the pre-P10 latency after P10.1 to 1.756× after P10.2 and 1.781×
in the final P10.5 overlap build. The three-channel F32 loop changed
when P10.2 unified it with the U8 reorder path. Prioritize this case
for a small fix. The 640×480 U8 C1 threshold and three-level pyramid
in the P10.5 OpenCV harness were 1.010× and 1.007× respectively.
The two harnesses disagree on those regressions.

These diagnostics do not override any per-pair failure. An internal
dispatch label identifies the path reported by that harness. See the
[Auto snapshot](../README.md#current-snapshot) for observed ISA evidence.

### Repeat and replay

Use the commands below for each internal suite, substituting `core_mat`
and `imgproc`. Set `B` to the frozen export, `source` to each revision in turn, `suite`
to the suite name, and `binary` and `csv` to separate output paths.
The benchmark directory is always from B. Keep the
binaries and every run separate. The M5 used Apple Clang 21. The EPYC
9334 used GCC 13.3 with `taskset -c 24` on each measured process.

```bash
export OMP_NUM_THREADS=1 OMP_DYNAMIC=false OPENBLAS_NUM_THREADS=1
c++ -O3 -DNDEBUG -std=c++17 -I"$source/include" \
  -I"$source/include/cvh/3rdparty/opencv_intrin" \
  "$B/benchmark/${suite}_header_benchmark.cpp" -o "$binary"
"$binary" --profile stable --warmup 2 --iters 20 --repeats 5 --output "$csv"
```

The [P8 replay program](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/benchmark/internal/evidence.py)
and policy are pinned because the current report interface has changed.
From a checkout with this history, run the following once per host. Exit 1
indicates a reproduced gate failure. Exit 2 indicates incomplete evidence.
The stored binary digests identify the original builds. The replay checks
CSV data and summaries and does not require the original executables.

```bash
host=apple-m5  # or epyc-9334
tools=$(mktemp -d)
git archive 0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c \
  benchmark/common/benchmark_report.py benchmark/gate_policy.json \
  benchmark/internal/evidence.py | tar -xf - -C "$tools"
python3 -B "$tools/benchmark/internal/evidence.py" \
  "benchmark/opencv_compare/results/2026-12-25-p11-regressions/$host" --require-pass
```

## Apple M5 retained Core cases

All six sessions observed NEON on all 76 rows. The two sets used the same
build and sampling fingerprints. The second set used a documentation and
reporting revision whose [frozen input hashes](../2026-12-25-product-auto/compare-inputs.sha256)
matched the first. Each set uses `(maximum − minimum) / minimum` of the
three cvh times per row, with the same 5% limit.

| Three runs | cvh source | Rows over 5% | Median spread |
| --- | --- | ---: | ---: |
| [Initial](apple-m5/retained/) | `5313fc2` | 70/76 | 12.51% |
| [After 60 seconds idle between benchmark suites](apple-m5/retained-recheck/) | `391ba8a` | 40/76 | 5.12% |

Thirty-eight rows failed both times. The M5 was a shared development host.
These observations cannot isolate the effects of load, scheduling or
temperature. No run was discarded. Repeat on an isolated ARM64 host.
Keep per-case output checksums in the next run. The frozen comparison
runner executes the probes but exports no per-case checksums for this
suite. Its process-wide sink includes the time-based macOS warmup and
cannot serve as a stable checksum. The internal checksum column above
refers only to the internal suites.

Use the [operator runner](../../README.md) with `--ops CORE_MAT_NEON_RETAINED
--profile stable --impls auto --threads 1 --warmup 5 --iters 100 --repeats 5`
for each session. The reports shorten machine paths and hostnames. The
OpenCV working tree flag records the same local `.gitignore` change described
in the [full comparison](../README.md#builds-and-reproduction).
