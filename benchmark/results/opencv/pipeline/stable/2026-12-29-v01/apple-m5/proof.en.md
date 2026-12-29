# cvh Pipeline · Apple M5 · v0.1

## Method

- Included sessions 1, 2, 3.
- See each input CSV for thread count, sampling and ring frame count.
- Each CSV passed the independent scalar-oracle validation before timing.
- The CV limit is 3%. 65 of 144 implementation rows exceeded it.
- Input files
  - `benchmark/results/opencv/pipeline/stable/2026-12-29-v01/apple-m5/pipeline-1.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-29-v01/apple-m5/pipeline-2.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-29-v01/apple-m5/pipeline-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| PF1 | hot | 0.933x, 0.925x, 0.916x | 0.925x | [0.916x, 0.933x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF1 | streaming | 0.930x, 0.914x, 0.913x | 0.919x | [0.913x, 0.930x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.083x, 1.075x, 1.070x | 1.076x | [1.070x, 1.083x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | streaming | 1.077x, 1.079x, 1.069x | 1.075x | [1.069x, 1.079x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 0.595x, 0.607x, 0.617x | 0.607x | [0.595x, 0.617x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.614x, 0.617x, 0.621x | 0.617x | [0.614x, 0.621x] | 2/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 1.143x, 1.141x, 1.134x | 1.139x | [1.134x, 1.143x] | 2/3 | neon/neon | fail: CV gate; median < 1.20x |
| PF4 | streaming | 1.159x, 1.147x, 1.106x | 1.137x | [1.106x, 1.159x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x |
| PF5 | hot | 3.497x, 3.514x, 3.469x | 3.493x | [3.469x, 3.514x] | 2/3 | neon/neon | fail: CV gate |
| PF5 | streaming | 3.175x, 3.173x, 3.233x | 3.194x | [3.173x, 3.233x] | 2/3 | neon/neon | fail: CV gate |
| PF6 | hot | 3.094x, 3.113x, 3.156x | 3.121x | [3.094x, 3.156x] | 1/3 | neon/neon | fail: CV gate |
| PF6 | streaming | 2.569x, 2.628x, 2.685x | 2.627x | [2.569x, 2.685x] | 2/3 | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 1.399x | 1.397x–1.400x | 6.438x | no | no | fail |
| streaming | 1.341x | 1.341x–1.341x | 6.112x | no | no | fail |

## Structural evidence

- L1 fused structure gate passed. Requires one group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per fused run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Interpretation

- The timing gates apply only to the measured inputs and cache modes. Check the device, actual dispatch, structure and sampling before making a performance claim.
- No exact predicate passes every frozen speed, confidence, and stability gate.
