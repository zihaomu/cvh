# P11 · GCC layout and EPYC regressions

**Keep the 8% limit.** On the EPYC 9334, changing the link position of the
same object files was enough to reverse a large U8 threshold gap. Two
other problems survived all four positions. F32 BGR-to-RGB and the
640×480 three-level U8 pyramid were slower than pre-P10 in 24 of 24 pairs.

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
