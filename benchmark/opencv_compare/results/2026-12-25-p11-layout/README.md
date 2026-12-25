# P11 · GCC layout and EPYC regressions

**Keep the 8% limit.** On the EPYC 9334, changing the link position of the
same object files was enough to reverse a large U8 threshold gap. Two
other problems survived all four positions. F32 BGR-to-RGB and the
640×480 three-level U8 pyramid were slower than pre-P10 in 24 of 24 pairs.
The [candidate retest](#candidate-retest) confirmed both target gains.
[Neither candidate passed the full gate](#odd-size-copy-and-decision).

## Historical control

[All 204 timed cases](pre/layout.csv) · [Metadata](pre/layout.meta.json) · [48 raw sessions and link identities](pre/sessions.zip)

Each number below compares current latency with pre-P10 latency. Lower
is faster. For each build and each layout we take the median of six runs.
The central ratio divides the median of the four current medians by the
equivalent pre-P10 statistic. The range covers all 16 combinations of
layout medians. It shows the observed spread across positions.
Each miss count uses the original paired times and a strict ratio above
1.08 before rounding. The four counts follow link pads 0, 16, 32 and 64
bytes. A pad label does not specify the resulting function address.

| Case · width × height | Misses out of six per layout | Central ratio | Range |
| --- | --- | ---: | ---: |
| F32 BGR to RGB · 640×480 | 6 / 6 / 6 / 6 | 1.7982 | 1.7622–1.8187 |
| U8 C1 buildPyramid · 640×480 | 6 / 6 / 6 / 6 | 1.1358 | 1.1261–1.1541 |
| U8 C1 pyrDown · 640×480 | 6 / 6 / 5 / 6 | 1.1427 | 1.1258–1.1560 |
| U8 C1 pyrDown · 1920×1080 | 6 / 6 / 6 / 6 | 1.1565 | 1.1489–1.1611 |
| U8 C1 binary threshold · 640×480 | 6 / 0 / 1 / 0 | 0.9978 | 0.6709–1.4879 |
| U8 C3 binary threshold · 640×480 | 6 / 0 / 0 / 0 | 1.0004 | 0.6950–1.4598 |
| F32 BGR to YUV · 640×480 | 6 / 4 / 6 / 3 | 1.0955 | 1.0823–1.1040 |

The four stable checks returned 1 with **99 / 86 / 88 / 97** misses,
370 of 4,896 comparisons. Fourteen cases missed in all six original
pairs. Five missed in all 24 with the entire range above the limit.
These were F32 BGR-to-RGB, the small pyramid, 1080p pyrDown and the
640×480 recreate and precomputed-kernel pyrDown cases. The other
pyramid sizes missed in 22 or 23 pairs. They still merit investigation.
Keep BGR-to-YUV on the watch list as well.

### Why threshold changed

For 640×480 C1 the old and current threshold dispatch bodies had the
following entry addresses modulo 64 and latencies in microseconds.
The columns are sorted by actual address, so the pads differ by build.

| Build | 0 | 16 | 32 | 48 |
| --- | ---: | ---: | ---: | ---: |
| Pre-P10 | 6.699 | 6.662 | 9.917 | 9.897 |
| Current | 6.658 | 6.653 | 9.901 | 9.913 |

All eight copies of the dispatch body had 1,690 matching instructions
after removing addresses, address comments and RIP-relative offsets
from GNU `objdump --no-show-raw-insn`. The linked objects stayed fixed
within each build. Moving the objects also moves other code. These
measurements establish sensitivity to placement and leave the precise
processor mechanism open. Do not credit a threshold speedup to a color
or pyramid edit.

### Reproducing the historical comparison

Use GCC 13.3.0, GNU ld 2.42, Linux x86-64 and the
[earlier inputs and build procedure](../2026-12-25-p11-gates/README.md#epyc-recheck-against-pre-p10).
The [Imgproc driver](https://github.com/zihaomu/cvh/commit/996b8078b75dbcd3fb3e157e87dc2f56db3ff7df)
is identical on both sides. The two unpadded binary hashes match
[the original record](../2026-12-25-p11-gates/epyc-9334/pre/meta.json).
A trial rebuild using absolute include paths changed the old executable.
We excluded it before measurement. Reproduce the old object using
`-O3 -DNDEBUG -std=c++17` and relative include directories
`build-perf-paired/p11/0802c8c/include` and its `cvh/3rdparty/opencv_intrin`
subdirectory. The current side uses the original CMake Release object.

Use the [linking procedure](../../../readme.md#gcc-链接布局对照) for each
object set. The pre-P10 F32 symbol contains `cvtcolor_swap_rb_3chIf`
where the current version has `reorder_threeIfLi3`. Check the corresponding
marker on each side. Alternate AB and BA for six sessions per layout on
CPU 8, one thread, `--profile stable --warmup 2 --iters 20 --repeats 5`.
The convexity case batches 4,096 calls. The archive includes the exact
order, timestamps, load averages, hashes and symbol offsets.

Five U8 cases changed dispatch with P10. Both revisions must reproduce
their own [recorded routes](../2026-12-25-p11-gates/epyc-9334/pre/)
throughout. All checksums match and one unsupported case stays in each
input. The standard paired checker handles these route changes. For isolated candidates, the layout checker also requires identical
routes across versions.

From the repository root, extract the ZIP to a fresh directory and set
`work` to that directory. This replays each historical gate in Bash.
Each returns 1 for valid data with misses. An input error returns 2.

```bash
for pad in 0 16 32 64; do
    pairs=()
    for i in 1 2 3 4 5 6; do
        pairs+=(--baseline "$work/pre/baseline/L$pad/s$i.csv"
                --current "$work/pre/current/L$pad/s$i.csv")
    done
    python3 -B benchmark/common/benchmark_report.py internal --suite imgproc --stable "${pairs[@]}"
done
```

## Candidate retest

The [two isolated patches](../2026-12-25-p11-gates/variants.json) are
unchanged. `twins` is the GCC x86-64 two-pixel F32 swap named `two` in the
patch record. `pyramid` shortens the half-width packing loop and keeps
the original color and threshold code. Both compare against the same
current headers as the historical study. These are cvh-to-cvh latency
ratios, independent of the public cvh vs OpenCV table.

| Target · 640×480 | Driver | Central ratio | Range | Misses | Aligned ratio | Aligned misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F32 BGR to RGB | Internal | 0.5986 | 0.5873–0.6073 | 0/24 | 0.6078 | 0/6 |
| F32 BGR to RGB | Full | 0.6269 | 0.6124–0.6312 | 0/24 | 0.5725 | 0/6 |
| U8 C1 buildPyramid | Internal | 0.7636 | 0.7596–0.8194 | 0/24 | 0.8194 | 0/6 |
| U8 C1 buildPyramid | Full | 0.8278 | 0.8215–0.8306 | 0/24 | 0.8320 | 0/6 |

The aligned experiment rebuilt all three versions with
`-O3 -DNDEBUG -falign-functions=64 -std=c++17`. All four probe families
had zero offsets modulo 64 in all six executables. The aligned column
uses the median of six paired ratios. Recompilation can change code
generation. It gives an independent check and cannot replace the
original Release results.

| Edit | Driver | Misses | Cases missing 6/6 at pad 0 | 24/24 | Aligned misses | Aligned 6/6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F32 | Internal | 153/4,896 | 2 | 0 | 35/1,224 | 1 |
| F32 | Full | 333/8,856 | 6 | 1 | 76/2,214 | 0 |
| Pyramid | Internal | 246/4,896 | 0 | 0 | 26/1,224 | 0 |
| Pyramid | Full | 320/8,856 | 3 | 1 | 42/2,214 | 0 |

- **F32.** Both F32 nearest-neighbor variants missed 6/6 on the original
  internal link and 0/18 on the others. The full 640×480 U8 threshold
  behaved the same way. With forced alignment, sparse 8-connected
  components with statistics at 320×240 missed 6/6 at 1.2516×. The
  four-position ratio for that case was 0.9991. Keep the default flags.
- **Pyramid.** The three-level internal U8 C1 cases improved at all three
  sizes. The 640×480 public pyrDown still had two individual misses.
  Full `checkRange` and `patchNaNs` each missed 6/6 on the original link
  and 0/18 elsewhere. Their central ratios were 0.9993 and 0.9958.
- **Both.** Only full-frame U8 C3 `getRectSubPix` at **641×479** exceeded
  the limit in every full pair. The central ratios were 1.1328 and
  1.1236. The other three sizes stayed close to parity. The aligned
  rebuilds showed 0.8751 and 0.9968 on the odd size.

### Evidence and replay

| Driver | Original links and three shifts | 64-byte alignment | Inputs |
| --- | --- | --- | --- |
| Internal · CPU 24 | [Cases](internal/layout.csv) · [Metadata](internal/layout.meta.json) | [Cases](internal/aligned.csv) · [Metadata](internal/aligned.meta.json) | [90 sessions](internal/sessions.zip) |
| Full · CPU 40 | [Cases](full/layout.csv) · [Metadata](full/layout.meta.json) | [Cases](full/aligned.csv) · [Metadata](full/aligned.meta.json) | [90 sessions](full/sessions.zip) |

The internal suite retains 204 valid cases with equal checksums and
dispatch. Full retains 369 valid cases with equal identities, algorithm,
dispatch, kernel and observed ISA fields. The full driver exports no
per-case checksums. Its process sink includes timing data. Both drivers
retain one unsupported case. Use the [earlier differential and dispatch
tests](../2026-12-25-p11-gates/README.md#isolated-product-experiments)
for correctness. No ISA is inferred from the machine or symbol names.

We used a shared EPYC 9334 host. The three studies overlapped on distinct
physical cores with separate L3 groups. CPU 40 is on the other socket.
Compare each pair within its study. Times across CPUs are not interchangeable.
Each process used one thread. The full driver used static OpenCV
[`d48bf69`](https://github.com/opencv/opencv/commit/d48bf69f65444a13f8a34b8982b083c1b78fa0e8).
Full CSV shapes put height first. Tables here use width first.

Each layout used all six orders of baseline, F32 and pyramid. The layout
order changed each round. We started the runs with a shell schedule
while finalizing the [runner](../../../internal/gcc_layout.py). Its
relinker reproduced all 24 binaries byte for byte. The six unpadded
binaries match the [earlier experiments](../2026-12-25-p11-gates/README.md#isolated-product-experiments).
After measurement we checked the link inputs and binaries and matched
every transferred CSV to its host hash. We appended the two digest
columns to the original session records for replay. The timing CSVs are
unchanged. The archive hash appears in each aligned metadata file.

Use fresh directories under a build tree. These commands replay the
four positions from each archive. Both report status 1 for valid
comparisons with misses and reproduce the published files byte for byte.

```bash
reports=benchmark/opencv_compare/results/2026-12-25-p11-layout
for driver in internal full; do
    directory="$work/$driver"
    python3 -m zipfile -e "$reports/$driver/sessions.zip" "$directory"
    result=0
    python3 -B benchmark/internal/gcc_layout.py --driver "$driver" \
      --replay "$directory/raw" --output "$directory/replay" || result=$?
    test "$result" -eq 1 || exit 1
    for file in layout.csv layout.meta.json; do
        cmp "$directory/replay/$file" "$reports/$driver/$file" || exit 1
    done
done
```

For aligned inputs use the six-pair procedure above on `aligned/*/L0`.
Compare each `twins` or `pyramid` CSV with the same-numbered `baseline`
CSV. The internal checker uses `median_ms` and full uses `cvh_ms`.
The aligned CSVs retain both times for all six pairs.

## Odd-size copy and decision

**Keep both candidates out of the product.** The target gains survive
substantial layout changes. Other cases still fail the paired gate.
The four-link study alone cannot attribute a slowdown to an algorithm,
even when it repeats in every pair.

[Matched positions](matched/matched.csv) · [Metadata](matched/matched.meta.json) · [72 sessions](matched/sessions.zip)

[Path control](paths/paths.csv) · [Metadata](paths/paths.meta.json) · [18 sessions](paths/sessions.zip)

The full driver requests an integer-origin patch at the source size.
For 641×479 U8 C3 the [copy path](../../../../include/cvh/imgproc/rect_sub_pix.h)
copies 1,923 bytes per row. The U8-to-U8 helper had 463 normalized
instructions in each original executable. The outer wrapper was 4,636
bytes for baseline and pyramid and 4,720 for F32. We therefore matched
both entry offsets, without assuming identical wrapper code.

For each of the three observed address pairs, we relinked each version
so that `nm -S` reported the exact same linker addresses. This leaves
runtime load addresses and data placement uncontrolled. P3 repeats the
original binaries with no relinking. All 72 runs used the same argument
zero, `cvh_benchmark_opencv_compare`, and `--output timing.csv` in separate
working directories. The `pad` column of this session log is a position
index. Actual byte counts are in `links.json`.

| Position | Wrapper / helper address in hex | Link pads in bytes¹ | F32 ratio · misses | Pyramid ratio · misses |
| --- | --- | --- | ---: | ---: |
| P0 | 195f00 / 1772f0 | 3632 / 2960 / 3568 | 0.9888 · 0/6 | 0.9970 · 1/6 |
| P1 | 1961a0 / 177590 | 4304 / 3632 / 4240 | 1.0086 · 0/6 | 1.0043 · 0/6 |
| P2 | 195f40 / 177330 | 3696 / 3024 / 3632 | 0.9954 · 0/6 | 0.9938 · 0/6 |
| P3 | Each original pair | 0 / 0 / 0 | 0.9860 · 0/6 | 0.9886 · 0/6 |

¹ Baseline / F32 / pyramid. Each ratio is the median of six paired
latency ratios on CPU 40. Both P3 comparisons previously missed 6/6 on
the original link. Neither repeated here. The absence of the slowdown
in P3 prevents attributing its disappearance to the matched addresses.

To isolate the output argument we then used **one unmodified baseline
binary** under all three original output path patterns on CPU 40.
The role labels identify filenames only. We rotated all six orders.
The odd-size ratios were 1.0227 and 1.0153 with one and zero misses.
The path alone did not reproduce the effect. Leave its cause open.

The matched-position study retained 393/8,856 full-suite misses for F32
and 228/8,856 for pyramid. None failed all 24 pairs. F32 BGR-to-RGB
itself had zero misses. The three-level pyramid had two on P3, in rounds
2 and 4, at 0.096119 vs 0.084000 ms and 0.098559 vs 0.084333 ms.
The controls used the same full driver, sampling, CPU and validation as
the first pass. To recompute either table, group the archived `cvh_ms`
by case, position where applicable, and session. Divide each value by
its same-session baseline and count ratios above 1.08 before rounding.

Prioritize the isolated F32 change for the next quiet-host test. Keep
the shorter pyramid loop as a separate candidate. Review the two
pyramid misses, the aligned connected-components result and the
[earlier M5 failures](../2026-12-25-p11-gates/README.md#isolated-product-experiments)
before either change enters the headers. This study covers one Linux
GCC host. It makes no new performance claim for macOS.
