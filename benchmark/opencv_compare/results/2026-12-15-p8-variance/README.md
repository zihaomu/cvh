# P8 regression checks under lighter load

**Release remains on hold.** Both Linux runners reproduced
at least one slowdown. The 640×480 C3 insertion repeatedly missed on
Intel Xeon 8573C and stayed within the limit on AMD EPYC 7763.
On Apple M5 none of the 37 previously unstable cases again exceeded the
8% limit in five of six pairs. Three other cases failed all six. The
same-binary measurements below separate run-to-run variation from
persistent differences between the two builds.

## Scope and evidence

The [previous report](../2026-12-14-p8-dispatch/README.md) defined the
targets before this run. Each machine compared its own baseline
[5aded64](https://github.com/zihaomu/cvh/commit/5aded649ee81374e32b51fc4bbdd376daa860009)
with the same product sources as [8bcf50b](https://github.com/zihaomu/cvh/commit/8bcf50bb11a296d604a317ccee4f282da9aedf37).
Apple reused the five [original executables](apple-m5/binaries.sha256).
[Linux CI](https://github.com/zihaomu/cvh/actions/runs/49438659058)
built [ddbd529](https://github.com/zihaomu/cvh/commit/ddbd529e12ad37f16c19ca89b0b64ff82da14d7a),
which changes the measurement script, workflow and documentation. There
are no changes to the headers, case definitions, timing or gate code.
The [three-platform correctness checks](https://github.com/zihaomu/cvh/actions/runs/49286438101)
and full Auto, UI and scalar comparisons remain those of the previous report.

Each pair uses Release, one thread, the stable profile, two warmups, 20
iterations and five repeats. A is the baseline and B is the candidate.
Each host ran AB, BA, AB. Apple also ran BA, AB, BA using the same binaries.
The [gate](../../../common/benchmark_report.py) tests each case in each
pair with `candidate_ms / baseline_ms - 1.0 > 0.08`. The tables report
medians of the paired time ratios. A ratio above one means slower cvh
relative to its baseline. No timings are pooled across machines.

## Linux x86-64

The two [independent jobs](https://github.com/zihaomu/cvh/actions/runs/49438659058)
used GCC 15.2.0 on the same CPU models involved in the earlier reports.
Both compared all 920 cases. Checksums and dispatch matched the previous
Linux archive for the corresponding side in every case.

| Runner | 640×480 C3 insertChannel | 32×32 C1 matrix MIN | 1920×1080 C3 release and create | Norm and Transform |
| --- | --- | --- | --- | --- |
| [Xeon Platinum 8573C](linux-1/tracked-cases.csv) | 1.087 (3/3) | 1.070 (1/3) | 1.077 (0/3) | 0/48 |
| [EPYC 7763](linux-2/tracked-cases.csv) | 1.021 (0/3) | 1.041 (0/3) | 1.094 (2/3) | 5/48 |

Each of the first three columns gives the paired ratio and the number
of failures out of three. The final column counts failed pairs out of
48 for the 15 U8 Norm cases and one affine transform that triggered the
[earlier rollback](../2026-12-14-p8-residual/README.md).

On Xeon the C3 insert medians were 0.058979 and 0.064114 ms. All three
ratios exceeded the limit, as they did in the previous Xeon run. On EPYC
all five misses among the 16 rollback cases occurred in different cases.
None of those 16 cases exceeded the limit in all three pairs on either
machine. The 1920×1080 release and create medians differed by 4 ns on
Xeon and 6 ns on EPYC. Xeon also recorded three misses for 640×480 C3
release and create. The smaller MIN case missed once across the two
runners. Keep the absolute times visible when interpreting these ratios.

The insertion case went through [mixChannels](../../../../include/cvh/core/detail/array_impl.hpp)
and the [byte insertion loop](../../../../include/cvh/core/detail/channels_ui.hpp).
The U8 MIN case used [integer UI arithmetic](../../../../include/cvh/core/detail/basic_op_impl.hpp).
The x86 floating-point extrema branch does not apply to this input.
Release and creation exercise [Mat storage and ROI metadata](../../../../include/cvh/core/detail/mat_impl.hpp).
The benchmark checks the element count after allocation and does not
write a full frame. It measures allocation and header work. The internal
CSV records dispatch. It cannot establish the executed ISA for these rows.

## Apple M5

[CPU samples](apple-m5/cpu.csv) consist of two-second `iostat` windows
about ten seconds apart, labeled in UTC. Median system CPU idle was 78%
during internal testing (61 samples) and 71% during Pipeline (9 samples).
The [session log](apple-m5/load.txt) records battery power, load averages
and no reported thermal warning at the start or finish. There was no
equivalent continuous trace in the previous run. The experiment cannot
isolate frequency, scheduling, background work or thermal effects.

### How much variation occurred with identical code?

For each binary and each case, compare sessions 1 and 2, 3 and 4, and 5
and 6. Count an absolute timing spread when the larger positive median
divided by the smaller exceeds 1.08. Each date has 920 cases × two
binaries × three comparisons. These [same-binary checks](apple-m5/within-binary.csv)
measure repeatability separately from the release gate.

| Day | Later run slower by over 8% | Earlier run slower by over 8% | Combined |
| --- | ---: | ---: | ---: |
| Dec 14 | 2,142 | 2,055 | 4,197 / 5,520 (76.0%) |
| Dec 15 | 473 | 274 | 747 / 5,518 (13.5%) |

Two comparisons of `IS_CONTOUR_CONVEX` contain a zero timing at the
recorded precision. All raw cases and gate results remain in the archive.
Derived ratios requiring positive timings are blank. The improvement
in repeatability with unchanged executables shows a substantial source
of variation independent of the implementation.

Of the [37 tracked cases](apple-m5/tracked-cases.csv), 19 stayed within
8% throughout. Fourteen exceeded the limit once, two twice, one three
times and one four times. All 920 case checksums and dispatch labels
matched the corresponding binary in the earlier run.

| 640×480 U8 C3 case | Dec 14 ratio | Dec 15 ratio | Dec 15 failures |
| --- | ---: | ---: | ---: |
| Mean and standard deviation | 1.513 | 0.987 | 0/6 |
| Infinity norm of difference | 1.383 | 0.994 | 1/6 |
| Row average | 1.416 | 1.054 | 0/6 |

### Cases that still warrant investigation

| Case | Baseline median (ms) | Candidate median (ms) | Paired ratio | Failures |
| --- | ---: | ---: | ---: | ---: |
| 640×480 F32 BGR to RGB | 0.403623 | 0.454263 | 1.130 | 6/6 |
| 320×240 RETR_LIST, CHAIN_APPROX_SIMPLE | 0.086949 | 0.105905 | 1.208 | 6/6 |
| 32×32 U8 to F32 | 0.000040 | 0.000044 | 1.100 | 6/6 |
| 1920×1080 C3 create with alternating shapes | 0.000110 | 0.000127 | 1.147 | 5/6 |

The color and contour cases cost the most additional time among these
four. Their dispatch labels stayed `header_fastpath` and
`public_header_scalar`. The F32 channel swap and contour traversal source
are unchanged. Inspect their compiled loops and data layout before
attributing the slowdown to either algorithm. The conversion difference
is only four nanoseconds per call at the reported precision.

### Pipeline

The [three sessions](apple-m5/pipeline.en.md) used the previous Exact
normalization contract and the same OpenCV reference, binary and case
manifest. [Environment](apple-m5/environment.txt) records the existing
OpenCV `.gitignore` modification. With 20 warmups, 50 frames per sample,
15 samples, one thread and a 64 MiB streaming ring, 39 of 144 rows exceeded
3% CV, down from 138. Four of 12 case and cache combinations passed the
[full gate](apple-m5/pipeline-aggregate.csv). These include PF4 streaming,
PF5 hot and both modes of PF6. The other eight remain open. Replaying the
three raw inputs reproduced the aggregate CSV and report byte for byte.

## Full internal results

Each suite has 716 Core or 204 Imgproc cases per pair. Each cell lists
the failed cases in order. The last column counts cases failing in every
pair on that host.

| Host | Core | Imgproc | Every pair, Core / Imgproc |
| --- | --- | --- | --- |
| [Apple M5](apple-m5/all-cases.csv) | 111 / 82 / 53 / 53 / 45 / 52 | 3 / 6 / 8 / 7 / 6 / 23 | 1 / 2 |
| [Xeon 8573C](linux-1/all-cases.csv) | 33 / 31 / 42 | 3 / 3 / 0 | 6 / 0 |
| [EPYC 7763](linux-2/all-cases.csv) | 29 / 41 / 39 | 4 / 4 / 0 | 6 / 0 |

[Apple primary](apple-m5/internal/) and [reverse order](apple-m5/reverse-order/)
retain the raw CSV, JSON and per-pair reports. [Intel](linux-1/internal/)
and [AMD](linux-2/internal/) evidence includes the corresponding
[Intel environment](linux-1/environment.txt) and
[AMD environment](linux-2/environment.txt).
All 24 suite reports replayed with the same gate decisions. The first
and second AMD Core geometric means differed by one floating-point unit
in the last place when recomputed on macOS. The archive preserves the
original Linux values.

To repeat on a clean checkout of ddbd529 with no OpenCV dependency, use
the [internal-only mode](../../../../scripts/measure_candidate.sh) below.
Use a new evidence path each time. Look at each report even when the
workflow successfully publishes artifacts.

```bash
scripts/measure_candidate.sh 5aded649ee81374e32b51fc4bbdd376daa860009 build-p8-internal-evidence --internal-only
```

For the additional Apple checks, rerun the two executables for each suite
in BA, AB, BA order with the same flags, then use the existing
`--pipeline-only` mode with the pinned build. The case keys in
`all-cases.csv` follow the report generator. Prior counts refer to the
previous six Apple pairs or three Linux pairs. The two per-binary checksum
columns compare with that archive. The baseline-versus-candidate column
keeps the known numerical changes from the earlier report.
