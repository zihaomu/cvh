# P11 · cvh 0.1.0 release readiness

The product surface is frozen at [26df35c](https://github.com/zihaomu/cvh/commit/26df35cc98f0d3fb83cbe954743381f668e15a62).
The [API inventory](opencv-core-imgproc-api-coverage.md) covers 123 supported
operation families. Bayer demosaicing remains a preview. The ONNX example
is optional. Keep the product headers, build settings and benchmark inputs
fixed during measurement. Revalidate any change to those inputs.

| Step | Status | Exit criteria |
| --- | --- | --- |
| P11.1 · Scope | Complete | Consolidate docs, freeze API, pass the documentation checks. |
| P11.2 · Full comparison | In progress | Three single-thread Release Auto runs on M5 and EPYC, matching metadata, raw data, reports and README. |
| P11.3 · Regression review | Pending | Check internal regressions, the 76 retained Core cases and PF1–PF6 in both cache modes. Keep failed gates visible. |
| P11.4 · Distribution | Pending | Verify platform CI, sanitizers, upstream comparisons and external consumers of the source archive. |
| P11.5 · Release materials | Pending | Prepare CHANGELOG.md, CONTRIBUTING.md, SECURITY.md, release notes and a versioned archive with independent checksum verification. |
| P11.6 · Publication | On hold | Resolve release blockers, verify the final revision and obtain publication approval before tagging or publishing. |

Use the [release checks](ci.md#7-release-checks) and the
[Pipeline measurement rules](pipeline-performance-proof-plan.md).
Performance thresholds and numerical tolerances stay fixed. Record the exact
revision for each run and check for changes between that revision and any
release artifact. A passing operator comparison alone cannot authorize release.
