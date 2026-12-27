# cvh Pipeline · Apple M5 · P11

## Method

- Included sessions 1, 2, 3.
- See each input CSV for thread count, sampling and ring frame count.
- Each CSV passed the independent scalar-oracle validation before timing.
- The CV limit is 3%. 93 of 144 implementation rows exceeded it.
- Input files
  - `benchmark/results/opencv/pipeline/stable/2026-12-27-p11/apple-m5/pipeline-1.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-27-p11/apple-m5/pipeline-2.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-27-p11/apple-m5/pipeline-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| PF1 | hot | 0.883x, 0.947x, 0.923x | 0.917x | [0.883x, 0.947x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF1 | streaming | 0.924x, 0.928x, 0.928x | 0.927x | [0.924x, 0.928x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | hot | 1.048x, 1.068x, 1.078x | 1.064x | [1.048x, 1.078x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF2 | streaming | 1.080x, 1.082x, 1.080x | 1.080x | [1.080x, 1.082x] | 1/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | hot | 0.608x, 0.595x, 0.612x | 0.605x | [0.595x, 0.612x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | streaming | 0.627x, 0.607x, 0.625x | 0.620x | [0.607x, 0.627x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | hot | 1.119x, 1.150x, 1.092x | 1.120x | [1.092x, 1.150x] | 2/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | streaming | 1.117x, 1.102x, 1.084x | 1.101x | [1.084x, 1.117x] | 0/3 | neon/neon | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF5 | hot | 3.523x, 3.513x, 3.539x | 3.525x | [3.513x, 3.539x] | 1/3 | neon/neon | fail: CV gate |
| PF5 | streaming | 3.130x, 3.385x, 3.301x | 3.270x | [3.130x, 3.385x] | 1/3 | neon/neon | fail: CV gate |
| PF6 | hot | 3.188x, 3.534x, 3.631x | 3.446x | [3.188x, 3.631x] | 1/3 | neon/neon | fail: CV gate |
| PF6 | streaming | 2.313x, 2.395x, 2.343x | 2.350x | [2.313x, 2.395x] | 1/3 | neon/neon | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 1.415x | 1.385x–1.431x | 6.514x | no | no | fail |
| streaming | 1.318x | 1.310x–1.326x | 5.999x | no | no | fail |

## Structural evidence

- L1 fused structure gate passed. Requires one group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per fused run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Interpretation

- The timing gates apply only to the measured inputs and cache modes. Check the device, actual dispatch, structure and sampling before making a performance claim.
- No exact predicate passes every frozen speed, confidence, and stability gate.
