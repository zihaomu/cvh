# P11.3K · M5 Accumulate cycle variation

**The route to the vector add changes the frequency of slow calls.**
In the second experiment, 429 of 900 stock calls took at least 300,000
cycles. With the add immediately after the U8 conversion and destination
load, only one did. The paired median reduction was 20.4% in cycles and
20.4% in the driver's elapsed time. Three of 18 elapsed-time comparisons
still exceeded the original 8% limit. Keep the default implementation
and the failed gate.

These are interventions in diagnostic assembly for the 640×480
continuous U8 C1 to F32 case. They isolate the inner loop in
[Accumulate](../../../../include/cvh/imgproc/accumulate.h).
They do not establish which processor resource caused the variation
or how much a portable C++ change would save.

## What changed

Apple M5, macOS 27.2.1, Apple Clang 21, optimized Release, one thread.
A is `13902c2`, B is `1545fef` and C reruns the A executable. The
[earlier trace](../2026-12-26-p11-call-checks/m5.md) showed calls near
185,000, 255,000 and 324,000 cycles with nearly equal instruction counts.
We retained its descriptive bands of at most 230,000 and at least 300,000
cycles. All other calls are in the middle band.

The compiled loop processes four pixels at a time, 76,800 iterations per
image. It reloads the type from the Mat flags, branches to the U8 load
and conversion, reads the previous destination, then uses two taken
branches to select the add before jumping back to the store.
We changed specific [instruction words](instructions.csv) in scratch
copies of the Phase 1 assembly. The enclosing function, its entry and the
rest of the text section held their positions within each revision.

### Input depth

Each row covers 18 processes and 900 calls. The first experiment
retained the operation dispatch. `constant` supplies zero for U8 instead
of loading the flags. `direct` replaces the conditional depth branch with
an unconditional jump to the U8 block. `both` makes both substitutions.
These substitutions require the fixed U8 inputs and must never be used
as a general implementation.

| Variant | Low | Middle | High | Processes spanning both bands | Cycles vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 292 | 260 | 348 | 6 | 1.000× |
| Constant flags | 307 | 173 | 420 | 5 | 1.002× |
| Direct jump | 209 | 320 | 371 | 5 | 1.005× |
| Both | 365 | 224 | 311 | 7 | 0.933× |

A process spans both bands when at least five calls fall in each.
All four variants reached both extremes within a single process.
Removing the dependency on the depth load did not resolve the variation.

### Operation dispatch

The second experiment restored the original depth check and repeated
the stock measurements. `near` moves the add closer but retains a taken
jump to it. `fallthrough` reverses that condition so Add proceeds to
the next instruction. `inline` checks for a nonzero operation after the
U8 conversion and destination load. Add continues directly to the sum
and jumps to the existing store. Other operations take a separate path.

| Variant | Low | Middle | High | Cycles vs stock | Time vs stock | Time > 1.08 × stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 283 | 188 | 429 | 1.000× | 1.000× | 0/18 |
| Near | 192 | 232 | 476 | 1.005× | 1.121× | 9/18 |
| Fallthrough | 125 | 755 | 20 | 0.960× | 0.988× | 8/18 |
| Inline | 826 | 73 | 1 | 0.796× | 0.796× | 3/18 |

The first three variants each had a median of 1,674,917 instructions.
Changing the direction of a branch and the location of the add shifted
many calls from the high to the middle band at this count. Inline
also removed two instructions per iteration. The measured difference
of 153,600 instructions agrees with that reduction. This last contrast
combines a shorter path and fewer taken branches.

**Controls.** Of the calls without a recorded switch, fault or wall
time above 1.08 times thread CPU time, 412/865 were high for stock,
439/857 for near, 1/816 for fallthrough and 0/841 for inline.
The tables above include all calls. The one-minute load average at
process start ranged from 3.32 to 12.20 in the second experiment.
The unchanged Bayer control had a paired cycle ratio of 1.000× for
inline vs stock, rounded to three decimals. It also had elapsed-time
misses. These checks leave room for scheduling and other machine effects.

**Decision.** Inline used fewer cycles in 16/18 comparisons and less
elapsed time in 14/18. Its [cycle ratios by role](contrasts.csv) were
0.889× for A, 0.858× for B and 0.573× for C. The different results for
A and C on identical executables limit the precision of the estimate.
If pursuing this path, test selecting the operation outside the vector
loop in shared C++ and inspect the generated code. Require independent
validation of all operations, types, masks and tails on both platforms
before considering a product change.

## Measurement and replay

1. Use the [same Release builds](../2026-12-26-p11-f32-swap/README.md#measurement-and-replay)
   and `call.diff` from the [P11.3I archive](../2026-12-26-p11-call-checks/m5-calls.zip).
   Emit the traced Phase 1 translation unit with `-S` using its original
   flags, then assemble and relink with the unchanged remaining objects.
   The reassembled stock kernel matched the earlier entry and kernel
   bytes on each side. The whole executable and text hashes changed.
   Compare only with stock measured in the same experiment.
2. The [metadata](m5.meta.json) identifies the inputs and file hashes.
   To reproduce the interventions, use the kernel-relative offsets and
   ARM64 words in `instructions.csv`. Verify the existing words before
   substituting instructions in scratch assembly. Check `nm -n` and
   compare the complete `__TEXT,__text` section after linking. Only
   the listed words may differ within a revision. The [raw archive](m5.zip)
   contains `depth` and `operation` directories with separate `timing.json`
   manifests. Each records addresses, hashes and the order of 72 runs.
3. Use `CVH_CALL_TRACE=1`, a three-second process warmup, user-initiated
   QoS and the recorded full Auto flags. Rotate four variants over six
   sessions, cycling through all A/B/C orders per variant. Preserve the
   370-row inventory. Check both output hashes and dispatch against the
   [original cases](../2026-12-26-p11-f32-swap-isolation/apple-m5/focus.csv).
   Accumulate reported `opencv_ui` and Bayer `public_header_baseline`.
   Observed ISA remained unknown. The counters cover the process around
   each call. Do not subtract probe overhead.
4. For each operator in each process, exclude call indices 0 and 1.
   The [run table](runs.csv) uses medians over indices 2–51 and totals
   for the fastest ten-call block by wall time. The driver reports the
   minimum of five block means as `cvh_ms`. Divide each variant by its
   stock value for the same stage, role and session. The tables use the
   median of those 18 ratios. The [summary](summary.csv) also gives
   extrema and medians across process medians. `versus_stock` and
   `faster` refer to cycles. `time_ratio` uses `cvh_ms`.
5. Keep [B/A and C/A](pairs.csv) separate from the interventions.
   Across the eight groups, Accumulate had 19/48 B/A and 14/48 C/A
   misses. Bayer had 12/48 and 7/48. Using thread time for the selected
   block or choosing the best thread-time block independently gave the
   same decisions. These diagnostic comparisons do not replace any
   acceptance run.
