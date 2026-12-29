# P12.8.3 · First-index ROI ratios

This table supersedes four rounded values in the
[original ROI summary](repairs.md#input-distribution-and-second-check).
Independent review caught a second rounding step. All raw measurements,
8% comparisons and decisions are unchanged. Keep #37 in draft.

| Host | Reference | Width 1920 | Median | Three decimals |
| --- | --- | --- | ---: | ---: |
| M5 | Original | Largest initial U8 first ratio, periodic maximum | 0.716474941 | 0.716 |
| EPYC | Original | Largest initial U8 first ratio, descending maximum | 0.765483308 | 0.765 |
| M5 | #35 | U8 descending last maximum, second series | 0.830480984 | 0.830 |
| M5 | #35 | F32 descending first maximum, second series | 1.033479582 | 1.033 |

[All 384 ratios](roi.csv) · [Input and output hashes](roi.meta.json)
· [M5 raw](apple-m5/trials.zip) · [EPYC raw](epyc-9334/trials.zip)

For each series, match the six rounds, type, width, pattern, tie
rule and extreme. Divide the median_ms of p128-first by the paired
reference with exact fractions. Sort the six ratios and average the
middle two. Round directly to each displayed precision. The over
column lists zero-based rounds whose exact ratio exceeded 1.08.
The initial series uses 07e5882. The second series uses 07e5882 and
p127-static (#35) separately, sharing the same #37 measurements.
