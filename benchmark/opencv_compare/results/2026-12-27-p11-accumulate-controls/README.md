# Accumulate Weighted on EPYC · repeat and CPU controls

**Keep [PR #29](https://github.com/zihaomu/cvh/pull/29) in draft.**
The 16-byte link again missed at 640×480. The 64-byte link
missed at a different size. Both new misses exceeded **both** baseline
processes in their triplets. The candidate saved 6.1–9.2% by paired
median across sizes and positions in the forward runs. The 8% per-pair
decision remains blocked.

## The four original misses

We used the exact executables from the [second C++ trial](../2026-12-26-p11-accumulate-dispatch/README.md#acceptance).
A is the F32 swap build. B also specializes Accumulate by operation
and reads the input depth once. The [original 72 pairs](original.csv)
cover three sizes × four positions × six rounds. The four misses came
from three processes. Each number below divides the candidate's time
by its paired baseline time.

| Original padding | Original round | Size | Original ratio | New forward result at the same position and size |
| --- | ---: | --- | ---: | --- |
| 16 | 2 | 1920×1080 | 1.511× | 0/6 misses |
| 16 | 6 | 640×480 | 1.402× | 1/6, round 1 at 1.463× |
| 64 | 4 | 640×480 | 1.559× | 0/6 misses |
| 64 | 4 | 1280×720 | 1.560× | 0/6 misses |

The additional miss was **1920×1080 at 64 bytes**, round two. Its
median was 475.15 µs against 334.77 and 335.39 µs. Its minimum
was 314.26 µs. At 16 bytes the 640×480 miss lasted across the
repeats, with minimum 75.09 and median 75.22 µs against baseline
medians of 51.42 and 53.70 µs. The preceding equalization also
slowed in that process. These observations do not establish the
cause of either event.

## Same executables, both directions

Each row used CPU 24, one thread, two warmups, 20 iterations per repeat
and five repeats with the stable suite's existing case overrides.
Six rounds covered all orders of the three processes. A prime denotes
another invocation of the same executable. The forward series puts
A in both control slots, the reverse series puts B in both.
Compare the first B with A in each triplet, then check the other copy.
The two comparisons share a process and are dependent.

| Archive in collection order | Roles | Weighted misses vs first / second copy, each out of 18 | Raw driver misses / controls, each out of 1,224 |
| --- | --- | --- | --- |
| [16ab](16ab.zip) | A, B, A′ | 1 / 1 | 68 / 15 |
| [64ab](64ab.zip) | A, B, A′ | 1 / 1 | 35 / 19 |
| [64ba](64ba.zip) | B, A, B′ | 0 / 0 | 48 / 20 |
| [16ba](16ba.zip) | B, A, B′ | 0 / 0 | 42 / 24 |

[Weighted ratios](weighted.csv) and [all 816 case records](cases.csv)
use candidate divided by baseline throughout. The raw collector always
divides its middle role by its first role, so its reverse reports test
A/B. Each raw report returned 1. All four series kept the same
inventory, checksums, per-build routes and measurement settings.
At both tested pads the two 640×480 F32 C4 nearest resize medians were within
1% of parity. Their [original default-link failures](../2026-12-27-p11-merge-review/README.md#what-prevents-an-exception)
remain open.

## How much can a sibling CPU affect the result?

The focused experiment retains the stable Weighted inputs, α = 0.125,
checksums and timing loop. It uses an isolated executable, so it cannot
decide the original links' gate. The main process always runs on CPU 24.
In the paired treatment a second process runs the same baseline workload.
CPU 88 shares its physical core. CPU 25 is a different core on the same
socket and shares the last-level cache. No system-wide settings changed.

| Extra workload | 640×480 | 1280×720 | 1920×1080 | Target misses without / with companion, each out of 18 |
| --- | ---: | ---: | ---: | ---: |
| [CPU 88](weighted-focus.csv) | 1.978× | 1.979× | 1.961× | 0 / 0 |
| [CPU 88, with child CPU time](cpu-weighted-focus.csv) | 1.937× | 1.922× | 1.918× | 2 / 0 |
| [CPU 25, with child CPU time](core-weighted-focus.csv) | 0.993× | 1.002× | 0.999× | 0 / 0 |

Each value is the median of six paired **candidate with companion /
candidate without companion** ratios. The baseline also slowed by
1.877–1.963× with the sibling occupied. Moving the extra work to CPU 25
kept baseline ratios within 2.3% of parity. The new links reported
`opencv_ui` after each timed case, with no independent
ISA observation. The original stable row's `scalar_baseline` is hardcoded.

The second series saw two misses in its fourth round without a deliberate
companion. B/A reached 1.418× and 1.326× at the two smaller sizes.
During this candidate process the sibling's scheduler counter advanced
by 48.39 ms. Counter updates can lag and even exceed the observation
window. We cannot infer precise overlap from that delta. The second
and third series also collected the companion's actual process CPU time.
It exceeded 99% of wall time in all twelve controlled triplets.

**Decision.** Competing work on a sibling can nearly double both times.
We do not have synchronized sibling records for the original four
misses. This experiment identifies a risk to control in future trials
and cannot label those failures as scheduler noise. Before promoting
the patch, repeat the original links on a reserved physical core with
both logical CPUs accounted for. Recheck the other three operations
and the earlier Resize and Canny results. Retain the signed row-length
and scalar dispatch reporting issues for the candidate review.

## Replay

[File and executable digests](controls.meta.json) tie each position to
the earlier GCC link manifest. Verify the matching `binary_sha256`
in `timing.json` against `raw/links.json` for both roles. Unpack one
archive into a new directory. The following command from the repository
root should return 1 and reproduce the full report byte for byte.

```bash
dir=benchmark/opencv_compare/results/2026-12-27-p11-accumulate-controls
work=$(mktemp -d)
group=16ab
unzip -q "$dir/$group.zip" -d "$work"
rc=0
python3 -B benchmark/internal/attribution.py --driver internal \
  --runs "$work/$group" --output "$work/replay.json" || rc=$?
test "$rc" -eq 1 && cmp "$work/$group.json" "$work/replay.json"
```

For the [first](focus.zip), [second](cpu-focus.zip) and [third](core-focus.zip)
focused archives, apply the included `diagnostic.diff` to a scratch copy
of the internal driver in each Release tree. Use `CVH_FOCUS=ACCUMULATE_WEIGHTED`.
The patch skips other cases and prints the observed dispatch tag after
timing. Check native build options and executable hashes in the two
`build.json` files. Compare `raw/timing.json` with the input CSV hashes
and each case's stable checksum. Use all six orders of A, B, A′ from
the collector. Run without the companion first on odd rounds and last
on even rounds. Launch the baseline companion with 400 iterations
40 ms before each treated triplet and ensure it remains active through
the last process. The third manifest names CPU 25 in `companion_cpu`.
CPU 88 remains the physical sibling throughout.
