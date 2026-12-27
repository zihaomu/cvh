# P11.3G–H · Timing attribution and M5 controls

**The 8% timing gate still fails.** On EPYC the only full case with six misses
was adaptive threshold. The effect depends on where the box mean code
is linked. On M5 the experiments do not support changing Bayer or
Accumulate to avoid their preceding operators or reuse of their output
addresses. Keep [PR #27](https://github.com/zihaomu/cvh/pull/27) in draft.

## Unmodified Release executables

A is `13902c2`, B is the F32 swap candidate `1545fef` and C reruns A in
a new process. Each dataset covers all six permutations on the same
host. The executable hashes match the [prior study](../2026-12-26-p11-f32-swap-isolation/README.md).
Every B/A or C/A above 1.08 counts. Ratios use cvh timings. The
[summary](attribution.csv) also includes the four historical replays.

| Fresh run | B/A misses | C/A misses | B misses in flagged rounds | F32 swap median B/A | Raw |
| --- | ---: | ---: | ---: | ---: | --- |
| EPYC internal · CPU 24 | 22/1,224 | 35/1,224 | 0 | 0.359× | [ZIP](epyc-internal.zip) |
| EPYC full · CPU 40 | 80/2,214 | 37/2,214 | 0 | 0.357× | [ZIP](epyc-full.zip) |
| M5 full · first | 624/2,214 | 551/2,214 | 410 | 0.732× | [ZIP](m5-original-full.zip) |
| M5 full · repeat | 772/2,214 | 728/2,214 | 211 | 0.798× | [ZIP](m5-repeat-full.zip) |

**Machine activity.** The [process counters](process-usage.csv) flag
involuntary scheduling switches together with wall time above 1.08× CPU
time. In the first M5 run A in round 2 and B in rounds 3 and 6 met this
condition. Wall time for A in round 2 was 34.7 s for 27.1 s of CPU time.
This can include I/O and other waits. A single process covers an entire
suite. Overlap with such a round does not establish per-call causality.
In older data without process counters, the median same-binary C/A
reached 1.0804× in M5 internal round 5, coinciding with 22 B/A misses.

**Layout.** With the original EPYC full links, adaptive threshold took
1.225× the baseline time by median paired ratio. Reusing the verified
four placements of these exact binaries gives 6, 1, 0 and 0 misses.
The layouts were measured once in the prior study. Across all 369 cases,
26 had disjoint timing ranges more than 8% apart for different placements
of the same build. No case met the joint criteria for persistent operator
loss. All 301 layout misses still count. The standalone layout comparison
still rejects the changed F32 dispatch. The combined report validates
each revision against its own recorded route before comparing revisions.

**Remaining evidence.** EPYC internal 320×240 sparse connected components
missed 5/6, with median B/A 1.087× and no same-binary scatter on that
case. There is no matching internal layout series here. Recheck it
independently. Both EPYC internal datasets agreed with the existing
stable report for candidate and control, including checksums. The
unmodified full driver does not export per-case output hashes.
A preliminary EPYC capture without process end times was excluded
before collecting the full dataset with the validated collector.

## M5 on the original links

The first series showed scheduling interference, so we ran one more
complete series with the same binaries and settings. In the repeat,
none of the processes met the off-CPU criterion. The median C/A across
all cases still reached 1.207× and 1.129× in rounds 1 and 2. Flagged
rounds in the table above combine these two signals. Neither signal
invalidates or discounts a pair.

| Operator | First B/A median · misses | Repeat B/A median · misses | C/A misses across both | B/A misses with OpenCV also above 1.08× |
| --- | ---: | ---: | ---: | ---: |
| Bayer BG → BGR | 1.037× · 2/6 | 1.171× · 4/6 | 4/12 | 3/6 |
| Accumulate | 0.963× · 3/6 | [1.168×](m5-original-summary.md) · 4/6 | 4/12 | 6/7 |

The [per-round timings](m5-original.csv) compare the OpenCV reference
in process B with the same reference in process A. All three OpenCV
backend object hashes matched. In round 3 of the repeat, both cvh targets
and the corresponding OpenCV calls slowed by 25–31%. Round 5 of the
first series and round 2 of the repeat each recorded a 1.96× Accumulate spike, versus
1.14× and 1.11× for OpenCV. In repeat round 4 the same cvh binary
measured 43.233 and 79.742 µs (1.84×). The two candidate spikes remain
unexplained. The same-binary spread and shared slowdowns argue for
checking process and per-call CPU scheduling before editing a kernel.
F32 BGR-to-RGB missed once in the first series and never in the repeat.

## M5 workload and memory checks

Use 640×480 continuous U8 C1 input, seed `0x51A7`. Bayer BG writes BGR.
Accumulate adds into F32 C1. Each role has six sessions. Within a session
compare modes for the **same role**. A and C run the same binary in
different processes. The following medians pool the 18 paired ratios,
including both baseline roles. They describe sensitivity to the workload.
They do not replace the six B/A comparisons.

| Paired timing ratio | Bayer | Accumulate |
| --- | ---: | ---: |
| Full / full without the immediately preceding case | 0.990× | 1.032× |
| Predecessor then target / target alone | 0.988× | 0.900× |
| Full / target alone | 1.056× | 1.090× |
| Rotating / reused buffers, no preparation | 1.036× | 1.031× |
| Rotating / reused buffers, input and output touched | 0.977× | 1.007× |
| Rotating / reused buffers, 64 MiB read | 0.987× | 1.002× |
| 64 MiB read / touch, reused buffers | 0.964× | 1.025× |
| 64 MiB read / touch, rotating buffers | 0.979× | 0.998× |

**Preceding workload.** The full driver pairs each cvh case with its
OpenCV reference. Drop only NV12 two-plane conversion before Bayer or
JET color mapping before Accumulate. In both cases the target reused the
preceding cvh output address 17/18 times in full and 0/18 after omission.
Full exceeded the shortened run by more than 8% in 2/18 and 7/18 pairs,
respectively. The reverse happened in 5/18 pairs for each. Running only
JET and Accumulate gave both fast and slow results compared with
Accumulate alone, with 7/18 above 1.08× and 9/18 below 1/1.08×.
Full versus isolated Accumulate also varied in both directions (9 and 7).
Inspect the [per-role contrasts](m5-contrasts.csv) before assigning a cause.

As a negative control, NV12 comes **after** Accumulate. Omitting NV12
still yielded four B/A misses and four C/A misses for Accumulate.
Cross-process timing changes can appear even when the prior workload
is unchanged. Address equality describes allocator reuse only.

**Cache and working set.** Preallocate 52 pairs of matrices. Reuse pair
zero or visit each pair once. Initialize Accumulate slot `j` to `j × src`
so that the input state matches the repeated additions. Read one byte per
128 bytes of both matrices or of a separate 64 MiB buffer before each
call, outside the timer. Preserve a third condition without either read.
Check that destinations stay in place. Drop two warmups and take the
minimum of five ten-call means. The reads change memory traffic. We did
not measure hardware cache misses or verify eviction. All pooled medians
for these buffer or cache comparisons stayed within 4% of parity. Individual
pairs still exceeded the limit.

In the instrumented full driver, Bayer had 0/6 B/A and 4/6 C/A misses.
Accumulate had 2/6 and 1/6. The [summary](m5-summary.csv) retains all
conditions, including the four B/A misses with touched reused Bayer
buffers. The [396 measurements](m5-runs.csv) include output hashes and
dispatch. Bayer reported `public_header_baseline` and Accumulate
`opencv_ui`. Observed ISA is unknown for both. Direct buffer probes
record the dispatch tag only. The output hashes after 52 calls matched
the [earlier isolated cases](../2026-12-26-p11-f32-swap-isolation/apple-m5/focus.csv).

**Fixed target address.** Run a second experiment that holds the target
input and destination addresses fixed inside each process. Test no
predecessor, the predecessor writing to a separate slot, and the
predecessor writing to the target slot. The latter two include the
standard OpenCV reference before the target. Check the actual pointers,
use both target slots, and cover all six condition orders per slot and
role. Refill the input and zero the Accumulate destination each time.

| Same / separate destination | Paired median | Above 1.08× | Below 1/1.08× |
| --- | ---: | ---: | ---: |
| Bayer | 0.9996× | 2/36 | 5/36 |
| Accumulate | 0.9985× | 7/36 | 4/36 |

These are 36 within-process contrasts per operator from 18 processes
and two slots. The [slot and role results](m5-fixed.csv) show no stable
8% penalty for writing to the same destination. The two slots within a
process share runtime conditions. Do not treat them as independent runs.
All 216 target measurements matched the earlier hashes and dispatch tags.

**Limits.** Each diagnostic uses one binary per revision for all its
modes. Instrumentation changed the [entry offsets](m5-symbols.csv).
Bayer A/B moved from 12/0 to 8/60 and then 36/24 modulo 64. The
Accumulate helper moved from 28/16 to 0/52 and then 48/36. The
[earlier placement control](../2026-12-26-p11-f32-swap-isolation/README.md)
also found misses at matched offsets. A changed offset alone cannot
explain these timings. Do not use the diagnostic runs to clear the
original failures.

## Reproduction

1. Use the [same Release configurations](../2026-12-26-p11-f32-swap/README.md#measurement-and-replay).
   See the [collector](../../../readme.md#超限原因复核) for a new run. To
   replay, extract one raw archive into an empty directory `$work`. Use
   `--driver internal --runs "$work/internal"` for EPYC internal. For
   EPYC full, also unpack the [prior layouts](../2026-12-26-p11-f32-swap-isolation/epyc-9334/layout.zip)
   there and run the following from the repository root. Omit `--layout`
   for M5 full. Each fresh report returns 1 for timing misses.
   [Metadata](attribution.meta.json) records hashes for all inputs,
   archives, tools and resulting reports.

```bash
python3 -B benchmark/internal/attribution.py --driver full \
  --runs "$work/full" --layout "$work/raw" --output "$work/report.json"
```

2. For M5 diagnostics, unpack the [context archive](m5-context.zip).
   Apply `diagnostic.diff` to scratch benchmark sources for each revision.
   Recompile the two changed translation units with the matching Release
   flags and relink with the original backend and Phase 2 objects. Use the
   [recorded flags and hashes](m5-context.meta.json) and the order in
   `timing.json`. Set `CVH_CONTEXT` to the recorded context and
   `CVH_ROTATION` to the session number minus one. Use a fresh process
   each time. Leave `CVH_PREVIOUS` unset. The regular modes write CSV and
   log addresses modulo 16 KiB, reuse flags and hashes to stderr.
   In `buffers` mode capture the stderr rows. Each `tN_ns` is a ten-call
   sum. Divide the smallest by 10,000,000 for milliseconds per call.
3. For the [fixed-address experiment](m5-fixed.zip), apply `fixed.diff`
   on top of the first patch and recompile only the Phase 1 header driver.
   Set `CVH_CONTEXT=buffers`, `CVH_PREVIOUS=1` and the same rotation rule.
   Record stderr using the [fixed run metadata](m5-fixed.meta.json).
   The preceding codes 0, 1 and 2 mean absent, other slot and same slot.
   Both experiments used single-thread Auto, user-initiated macOS QoS
   and three seconds of process warmup. The patches are diagnostic only.
