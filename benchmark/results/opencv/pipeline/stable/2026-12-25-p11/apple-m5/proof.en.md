# cvh Pipeline · Apple M5 · P11

## Method

- Included sessions 1, 2, 3.
- See each input CSV for thread count, sampling and ring frame count.
- Each CSV passed the independent scalar-oracle validation before timing.
- The CV limit is 3%. 105 of 144 implementation rows exceeded it.
- Input files
  - `pipeline-1.csv`
  - `pipeline-2.csv`
  - `pipeline-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| PF1 | hot | 0.965x, 0.917x, 0.920x | 0.934x | [0.917x, 0.965x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF1 | streaming | 0.913x, 0.928x, 0.901x | 0.914x | [0.901x, 0.928x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.064x, 1.106x, 1.082x | 1.084x | [1.064x, 1.106x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | streaming | 1.086x, 1.082x, 1.081x | 1.083x | [1.081x, 1.086x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 0.616x, 0.618x, 0.627x | 0.621x | [0.616x, 0.627x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.610x, 0.625x, 0.622x | 0.619x | [0.610x, 0.625x] | 3/3 | neon/neon | fail: median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 1.088x, 1.086x, 1.090x | 1.088x | [1.086x, 1.090x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | streaming | 1.103x, 1.068x, 1.091x | 1.088x | [1.068x, 1.103x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF5 | hot | 3.518x, 3.541x, 3.502x | 3.520x | [3.502x, 3.541x] | 1/3 | neon/neon | fail: CV gate |
| PF5 | streaming | 3.286x, 3.277x, 3.273x | 3.278x | [3.273x, 3.286x] | 0/3 | neon/neon | fail: CV gate |
| PF6 | hot | 3.518x, 3.336x, 3.589x | 3.479x | [3.336x, 3.589x] | 1/3 | neon/neon | fail: CV gate |
| PF6 | streaming | 2.334x, 2.332x, 2.343x | 2.336x | [2.332x, 2.343x] | 0/3 | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 1.425x | 1.415x–1.430x | 6.498x | no | no | fail |
| streaming | 1.312x | 1.311x–1.313x | 5.970x | no | no | fail |

## Structural evidence

- L1 fused structure gate passed. Requires one group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per fused run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Interpretation

- The timing gates apply only to the measured inputs and cache modes. Check the device, actual dispatch, structure and sampling before making a performance claim.
- No exact predicate passes every frozen speed, confidence, and stability gate.
