# Apple M5 Pipeline Linear exact-kernel evidence index

Status: final artifact map for the 2026-08-20 Linear-kernel decision.

## Authoritative evidence

- Raw sessions:
  [session 1](2026-08-20-apple-m5-linear-exact-kernels-v3-session-1.csv),
  [session 2](2026-08-20-apple-m5-linear-exact-kernels-v3-session-2.csv), and
  [session 3](2026-08-20-apple-m5-linear-exact-kernels-v3-session-3.csv), each
  with a same-name `.meta.json` companion.
- Aggregate:
  [formal v5 CSV](2026-08-20-apple-m5-linear-exact-kernels-v5-aggregate.csv)
  and its same-name `.meta.json` companion.
- Decision report:
  [formal v5 report](2026-08-20-apple-m5-linear-exact-kernels-v5-report.md).

The `v3` raw sessions bind full cvh/OpenCV commit and dirty declarations, both
source states, the OpenCV core/imgproc build, manifest, compare binary, CPU,
compiler, CMake options, and exact command. The `v5` aggregate/report enforce
the frozen sampling floor, validate those declarations across sessions, include
each raw CSV digest, and mark the evidence class as `formal`.

After raw capture, only the reporter's Markdown path rendering changed from
local absolute paths to repository-relative paths. The broad cvh source-state
digest therefore moved from the recorded `sha256:b5ee…a26b5` to
`sha256:b28d…02a7`; the measured compare executable remained exactly
`sha256:fef7…ae92`. No product or compiled benchmark source changed between the
v3 sessions and the v5 report regeneration.

## Preserved diagnostic artifacts

- `2026-08-20-apple-m5-linear-exact-kernels-session-{1,2,3}` and their first
  aggregate/report contain consistent performance numbers, but several
  required metadata fields are `unknown`. They are diagnostic only.
- The `v2-session-*` set and its `v2` aggregate/report added the first basic
  metadata declarations, while the `v3` aggregate/report validated those basic
  companions. They predate the final OpenCV source/build, manifest, binary,
  sampling-floor and CSV-digest gates.
- The `v4` aggregate/report first exercised all final evidence gates, but its
  Markdown rendered local OpenCV paths as absolute paths. The report received a
  portability-only path normalization after generation, so its original
  aggregate companion digest no longer designates the rendered file. The v5
  pair regenerates the same numeric decision with repository-relative Markdown
  paths and a matching companion; only v5 is authoritative.

No historical CSV, metadata, aggregate, or report was overwritten or deleted.

## Decision

- PF1/PF2/PF4 exact Linear kernels are retained as internal accelerators because
  they are materially faster than the prior fused scalar path and pass the
  correctness, fallback, boundary, allocation, and portability gates.
- None of those Linear predicates reaches the frozen `1.20x` OpenCV threshold.
  The PF1-PF6 family also fails in both cache modes, so no Linear, family, or
  edge-device advantage claim is authorized.
- The PF3 general-v1 prototype remains rolled back; its separate failure record
  is [the general-v1 rollback report](2026-08-20-apple-m5-linear-general-v1-rollback.md).
