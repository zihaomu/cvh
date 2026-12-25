# cvh Pipeline · AMD EPYC 9334 · P11

## Method

- Included sessions 1, 2, 3.
- See each input CSV for thread count, sampling and ring frame count.
- Each CSV passed the independent scalar-oracle validation before timing.
- The CV limit is 3%. 43 of 144 implementation rows exceeded it.
- Input files
  - `pipeline-1.csv`
  - `pipeline-2.csv`
  - `pipeline-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| PF1 | hot | 0.445x, 0.444x, 0.442x | 0.444x | [0.442x, 0.445x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.485x, 0.485x, 0.483x | 0.484x | [0.483x, 0.485x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.509x, 0.508x, 0.507x | 0.508x | [0.507x, 0.509x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.529x, 0.530x, 0.535x | 0.531x | [0.529x, 0.535x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.982x, 0.983x, 0.993x | 0.986x | [0.982x, 0.993x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 1.014x, 1.006x, 1.003x | 1.008x | [1.003x, 1.014x] | 3/3 | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 0.494x, 0.492x, 0.430x | 0.471x | [0.430x, 0.494x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.496x, 0.491x, 0.436x | 0.474x | [0.436x, 0.496x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 3.060x, 3.103x, 2.437x | 2.850x | [2.437x, 3.103x] | 2/3 | avx2/avx2 | fail: CV gate |
| PF5 | streaming | 2.126x, 2.126x, 2.127x | 2.126x | [2.126x, 2.127x] | 0/3 | avx2/avx2 | fail: CV gate |
| PF6 | hot | 2.645x, 2.678x, 2.203x | 2.499x | [2.203x, 2.678x] | 1/3 | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 1.846x, 1.853x, 1.850x | 1.849x | [1.846x, 1.853x] | 0/3 | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.952x | 0.895x–0.984x | 8.175x | no | no | fail |
| streaming | 0.886x | 0.874x–0.893x | 5.820x | no | no | fail |

## Structural evidence

- L1 fused structure gate passed. Requires one group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per fused run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Interpretation

- The timing gates apply only to the measured inputs and cache modes. Check the device, actual dispatch, structure and sampling before making a performance claim.
- No exact predicate passes every frozen speed, confidence, and stability gate.
