# Pipeline Internal Performance Results

这里保存经过审核、按日期命名的 Pipeline header-only 内部性能证据。滚动
`current.*` 和 CI quick 输出仍保持忽略；日期快照必须同时包含 Markdown、CSV 和
metadata，不能覆盖历史文件。

| 日期 | 报告 | 原始数据 | 元数据 |
| --- | --- | --- | --- |
| 2026-08-21 | [Fast Normalize v2 reciprocal A/B — diagnostic, rejected](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-diagnostic-report.md) | [aggregate](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-diagnostic-aggregate.csv), [S1](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-session-1.csv), [S2](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-session-2.csv), [S3](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-session-3.csv) | [aggregate](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-diagnostic-aggregate.meta.json), [S1](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-session-1.meta.json), [S2](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-session-2.meta.json), [S3](stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-session-3.meta.json) |
| 2026-08-10 | [P1 Supported audit](stable/2026-08-10-p1-supported-audit.md) | [CSV](stable/2026-08-10-p1-supported-audit.csv) | [metadata](stable/2026-08-10-p1-supported-audit.meta.json) |
| 2026-08-10 | [P1.7 U8/S8 quantize scalar evidence](stable/2026-08-10-p1-quantize-large-s8-evidence.md) | [CSV](stable/2026-08-10-p1-quantize-large-s8-evidence.csv) | [metadata](stable/2026-08-10-p1-quantize-large-s8-evidence.meta.json) |
| 2026-08-10 | [P1.7 quantize hot path restored — intermediate](stable/2026-08-10-p1-quantize-hotpath-restored.md) | [CSV](stable/2026-08-10-p1-quantize-hotpath-restored.csv) | [metadata](stable/2026-08-10-p1-quantize-hotpath-restored.meta.json) |
| 2026-08-10 | [P1.7 first quantize candidate — rejected](stable/2026-08-10-p1-quantize-scalar.md) | [CSV](stable/2026-08-10-p1-quantize-scalar.csv) | [metadata](stable/2026-08-10-p1-quantize-scalar.meta.json) |
| 2026-08-10 | [P1.6 YUV/letterbox hot path restored](stable/2026-08-10-p1-yuv-letterbox-hotpath-restored.md) | [CSV](stable/2026-08-10-p1-yuv-letterbox-hotpath-restored.csv) | [metadata](stable/2026-08-10-p1-yuv-letterbox-hotpath-restored.meta.json) |
| 2026-08-10 | [P1.6 first candidate — rejected](stable/2026-08-10-p1-yuv-letterbox-candidate.md) | [CSV](stable/2026-08-10-p1-yuv-letterbox-candidate.csv) | [metadata](stable/2026-08-10-p1-yuv-letterbox-candidate.meta.json) |
| 2026-08-10 | [P1 NEON candidate](stable/2026-08-10-p1-neon-candidate.md) | [CSV](stable/2026-08-10-p1-neon-candidate.csv) | [metadata](stable/2026-08-10-p1-neon-candidate.meta.json) |
| 2026-08-10 | [P1 scalar fused baseline](stable/2026-08-10-p1-scalar-fused-baseline.md) | [CSV](stable/2026-08-10-p1-scalar-fused-baseline.csv) | [metadata](stable/2026-08-10-p1-scalar-fused-baseline.meta.json) |

The 2026-08-21 strict formal reporter rejected sampling stability, so no formal
aggregate exists. The linked diagnostic bundle preserves the failed candidate
without qualifying as formal performance evidence.
