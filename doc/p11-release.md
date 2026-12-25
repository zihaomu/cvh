# P11 · cvh 0.1.0 release readiness

The product surface is frozen at [26df35c](https://github.com/zihaomu/cvh/commit/26df35cc98f0d3fb83cbe954743381f668e15a62).
The [API inventory](opencv-core-imgproc-api-coverage.md) covers 123 supported
operation families. Bayer demosaicing remains a preview. The ONNX example
is optional. Keep the product headers, build settings and benchmark inputs
fixed during measurement. Revalidate any change to those inputs.

| Step | Status | Exit criteria |
| --- | --- | --- |
| P11.1 · Scope | Complete | Consolidate docs, freeze API, pass the documentation checks. |
| P11.2 · Full comparison | Complete | Three single-thread Release Auto runs on M5 and EPYC, matching metadata, raw data, reports and README. |
| P11.3 · Regression review | In progress | Check internal regressions, the 76 retained Core cases and PF1–PF6 in both cache modes. Keep failed gates visible. |
| P11.4 · Distribution | In progress | Verify platform CI, sanitizers, upstream comparisons and external consumers of the source archive. |
| P11.5 · Release materials | In progress | Prepare CHANGELOG.md, CONTRIBUTING.md, SECURITY.md, release notes and a versioned archive with independent checksum verification. |
| P11.6 · Publication | On hold | Resolve release blockers, verify the final revision and obtain publication approval before tagging or publishing. |

Use the [release checks](ci.md#7-release-checks) and the
[Pipeline measurement rules](pipeline-performance-proof-plan.md).
Performance thresholds and numerical tolerances stay fixed. Record the exact
revision for each run and check for changes between that revision and any
release artifact. A passing operator comparison alone cannot authorize release.

## P11.2 measurements

The [six full runs](../benchmark/opencv_compare/results/README.md#current-snapshot)
used cvh `5313fc2` and OpenCV `d48bf69`. Each host recorded 369 valid cases and
one unsupported BGR-to-NV12 reference. The geometric mean of OpenCV time
divided by cvh time was 1.0201× on M5 and 0.8175× on EPYC 9334.
The switch from Xeon to EPYC prevents a direct Linux regression comparison.

## P11.3 report validation

The Pipeline report now uses the supplied device label and reports timing
decisions from the input rows. The previous template always named Apple M5
and described PF1–PF6 using an earlier experiment. Replaying the August M5
LUT-consumed sessions and the December M5 sessions produced byte-identical
aggregate CSVs before and after the wording change. The timing thresholds
and validation rules are unchanged.

## P11.4 distribution checks

Use the [source archive procedure](ci.md#verify-a-local-source-archive).
Run the examples outside the source tree with an installed package, direct
headers with optimization disabled and FetchContent pinned to a full Git
revision. Check header origins and runtime library dependencies. Validate
the final archive separately from the benchmark runs.

## P11.5 release materials

Review the [changelog](../CHANGELOG.md), [release notes](release-notes-0.1.0.md),
[contribution guide](../CONTRIBUTING.md) and
[private reporting instructions](../SECURITY.md). All version references
use `0.1.0`. Keep the release marked unreleased until the publication step.
