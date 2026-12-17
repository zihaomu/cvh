# P8 internal timing controls · 2026-12-17

**The 8% performance gate remains unmet.** On Apple M5 the same executable exceeded the limit
in all three pairs for 16 baseline cases and one candidate case. The sets did
not overlap. A repeated miss warrants investigation. Timing alone cannot tell
us which change caused it.

[Session counts](sessions.csv) · [Reporter](../../../common/benchmark_report.py) ·
[Measurement design](../../../../doc/cvh-v0.1-p8-performance-gate-design.md) ·
[Previous product results](../2026-12-15-p8-arm64/README.md)

## Method

Each side ran the full internal Release suite with one thread, stable inputs,
two warmups, 20 calls per sample and five samples. We compare medians in
milliseconds. Each session covers 716 Core and 204 supported Imgproc cases.
The inventory also includes the unsupported cubic resize case. The first
column of a pair is the denominator, even when that side ran second.
The order was AB, BA, AB within each suite. We retained all three pairs.
Each internal CSV names its algorithm and reported dispatch path. Executed
ISA is unknown. These controls do not measure OpenCV or Pipeline performance.

The original rule counts `current_ms / baseline_ms - 1.0 > 0.08`.
The diagnostic rule compares exact decimal values using `100 × current_ms > 108 × baseline_ms`.
Zero or invalid medians have no ratio. Totals below are original failure
counts per session. The last column counts cases exceeding 8% in all three.
See the per-suite JSON for the case keys, paths and boundary differences.

## M5 controls using identical binaries

| Both sides used | AB | BA | AB | 3 of 3 |
| --- | ---: | ---: | ---: | ---: |
| [5aded64](apple-m5/aa/) | 152 | 123 | 378 | 16 |
| [742cfe4](apple-m5/bb/) | 164 | 31 | 96 | 1 |

All 5,520 pairs had positive medians and unchanged checksums and dispatch
paths. One exact tie changed the diagnostic count by one in the
[second baseline Core pair](apple-m5/aa/core_mat_s2_report.md).
The 16 recurring baseline cases all used 640×480 inputs. The sole recurring
candidate case was PYR_DOWN, U8 C3 at 1920×1080. For the earlier 1080p
U8 C1 all-zero findNonZero concern, neither self-comparison exceeded
the directional limit. One pair was 28% faster, so variation in either
direction matters. The previous six baseline-to-candidate misses stay open.

For a separate measure of spread we divide the larger median by the smaller.
This exceeded 1.08 in 333 of 750 pairs where the shorter call took less than
1 µs, and in 698 of 2,466 pairs where both calls took at least 100 µs.
Neither spread nor recurrence replaces the directional test.

We checked the [four executable hashes](apple-m5/binaries.sha256) against the
[previous archive](../2026-12-15-p8-arm64/apple-m5/binaries.sha256) before
and after measurement. The machine ran on AC power, with no reported
thermal warning. The median idle fraction was 67% across 71 ten-second
intervals. We skipped the first cumulative reading in each log. Load and
order both varied. This sample does not isolate the effect of either one.

[Environment](apple-m5/environment.txt) · [Execution order](apple-m5/order.txt) ·
[Initial CPU log](apple-m5/cpu.txt) · [Resumed CPU log](apple-m5/cpu-resumed.txt)

The first run stopped after both Core CSVs were written because the reporter
tried to open `None_baseline.csv`. We retained both files, reran only their
comparison with the fix and continued with Imgproc. The first Linux run
[stopped with code 2](https://github.com/zihaomu/cvh/actions/runs/50002150785).
All recorded summaries use
[21e49d7](https://github.com/zihaomu/cvh/commit/21e49d76cf6e0156f7ac95f43db1ffc613289d9d).
Paths in summaries refer to their original run directories. The raw CSVs are
alongside the summaries in this archive.

## Linux controls using separate builds

[Two Linux runners](https://github.com/zihaomu/cvh/actions/runs/50002489458)
each compared 742cfe4 and 21e49d7 on an Intel Xeon 6975P-C. The product
headers, CMake configuration and C++ benchmarks were unchanged. For each
suite the baseline and current SHA-256 values differed. Each build's hash
matched across the two runners. These results describe two builds from the
same C++ sources. The M5 protocol above used one executable per control.

| Runner | AB | BA | AB | 3 of 3 |
| --- | ---: | ---: | ---: | ---: |
| [Linux 1](internal-linux-1/) | 28 | 48 | 30 | 5 |
| [Linux 2](internal-linux-2/) | 22 | 125 | 59 | 1 |

Both runs completed. All 5,520 pairs had valid timing, unchanged checksums
and unchanged dispatch labels. Eleven of twelve suite reports exceeded
the original limit. The one common 3/3 case was NORM,
`inf_diff_zero_project_default`, U8 C3 at 640×480. Its three differences
were +37.93%, +20.40%, +16.52% on runner 1 and +23.49%, +14.90%, +8.18%
on runner 2. The next controls should reuse a single binary and compare
independent builds at the same path. These hosts cannot settle the earlier
Xeon 8370C reshape question.

[First environment](internal-linux-1/environment.txt) ·
[First hashes](internal-linux-1/binaries.sha256) ·
[Second environment](internal-linux-2/environment.txt) ·
[Second hashes](internal-linux-2/binaries.sha256)

## M5 short-call diagnostic

The [shape benchmark](../../../imgproc_header_benchmark.cpp) creates
4,096 points. The last two are (4094, 166) and (4095, 222), followed by
(0, 0) and (1, 56) after wraparound. These produce opposite turns.
[The convexity loop](../../../../include/cvh/imgproc/detail/shape_impl.hpp)
returns false at index 1, so a checksum of zero is expected.
Inspection of both Release binaries with `otool -tvV` showed the iteration
counter, multiply and orientation test between the clock reads.
The full suites here recorded 2 or 4 ns per call after CSV rounding.
Eight of the twelve rows had minimum time zero, while their medians remained
positive. The nine invalid historical pairs involved zero **medians**.

We isolated this input in a temporary driver using the existing point
generator and timer. We kept checksums outside timing and verified the
iteration loop in both diagnostic binaries. A was 5aded64 and B was 742cfe4.
Each group used AB, BA, AB, BA, AB, BA with 15 samples per side per pair.

| Calls per batch | Zero batches / 180 | Batches ≥ 1 ms | Batch range | Disposition |
| ---: | ---: | ---: | ---: | --- |
| 20 | 44 | 0 | 0–417 ns | Three pairs had a zero median |
| 496,630 | 0 | 0 | 0.603–0.905 ms | Below target |
| 1,048,576 | 0 | 180 | 1.139–1.266 ms | Timing target met in this diagnostic |

The initial pilot used 131,072 calls per batch on both sides. The shortest
batch took 316,708 ns. Scaling to 1.2 ms and rounding up gave 496,630 calls.
That estimate was too low. We kept the failed group and tested one separate
fixed size. Scaling the 602,834 ns minimum of the failed group to 1.2 ms and
rounding up to a power of two gave 1,048,576. The six median changes ranged
from −0.72% to +0.71%. All checksums were zero. These groups used different
sampling from the original suites and cannot clear an earlier failure.

The next calibration should check measured batch durations before freezing
the shared iteration count, then validate it on independent samples. Retain
the total nanoseconds and call count. At about 1.1 ns per call, rounding
to six decimal places in milliseconds loses much of the signal even when
the batch itself is long enough.

[Initial pilot and two groups](apple-m5/convex/samples.csv) ·
[Fixed-size group](apple-m5/convex/fixed.csv) ·
[Diagnostic hashes](apple-m5/convex/binaries.sha256) ·
[Initial load](apple-m5/convex/load.txt) · [Fixed-size load](apple-m5/convex/fixed-load.txt)

<details>
<summary>Reproduce the isolated input</summary>

Compile this temporary driver separately against each source revision with
Apple Clang 21, `-O3 -DNDEBUG -std=c++17 -arch arm64` and include directories
`include`, `include/cvh/3rdparty/opencv_intrin` and `benchmark`.
Run each process with the batch size and 15 as its two arguments. Set
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 1.
Each call to the original helper returns one unrounded average. Multiplying
by the iteration count and converting to integer nanoseconds reconstructs
the batch duration before CSV rounding.

```cpp
#define main cvh_full_suite_main
#include "imgproc_header_benchmark.cpp"
#undef main

int main(int argc, char** argv)
{
    if (argc != 3) return 2;
    cvh_bench::Args args;
    args.profile = "stable";
    args.warmup = 2;
    args.iters = std::stoi(argv[1]);
    args.repeats = 1;
    const int samples = std::stoi(argv[2]);
    const auto points = cvh_bench::make_v01_shape_points(4096);
    bool flag = true;
    for (int index = 0; index < samples; ++index)
    {
        const auto result = cvh_bench::measure_component(
            [&]() { flag = cvh::isContourConvex(points); },
            [&]() { return flag ? 1u : 0u; }, args);
        if (result.checksum != 0 || result.min_ms != result.median_ms) return 3;
        const auto batch_ns = std::llround(result.median_ms * 1000000.0 * args.iters);
        std::cout << index + 1 << ',' << args.iters << ',' << batch_ns << ',' << result.checksum << '\n';
    }
    return 0;
}
```

</details>
