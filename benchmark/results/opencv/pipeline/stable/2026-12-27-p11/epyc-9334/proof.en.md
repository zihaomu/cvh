# cvh Pipeline · AMD EPYC 9334 · P11

## Method

- Included sessions 1, 2, 3.
- See each input CSV for thread count, sampling and ring frame count.
- Each CSV passed the independent scalar-oracle validation before timing.
- The CV limit is 3%. 36 of 144 implementation rows exceeded it.
- Input files
  - `benchmark/results/opencv/pipeline/stable/2026-12-27-p11/epyc-9334/pipeline-1.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-27-p11/epyc-9334/pipeline-2.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-27-p11/epyc-9334/pipeline-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| PF1 | hot | 0.445x, 0.445x, 0.445x | 0.445x | [0.445x, 0.445x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.483x, 0.484x, 0.487x | 0.485x | [0.483x, 0.487x] | 0/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.506x, 0.499x, 0.506x | 0.504x | [0.499x, 0.506x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.535x, 0.533x, 0.523x | 0.530x | [0.523x, 0.535x] | 0/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.975x, 0.968x, 0.977x | 0.973x | [0.968x, 0.977x] | 3/3 | avx2/avx2 | fail: median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 1.006x, 1.011x, 1.000x | 1.006x | [1.000x, 1.011x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 0.496x, 0.492x, 0.491x | 0.493x | [0.491x, 0.496x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.496x, 0.494x, 0.493x | 0.494x | [0.493x, 0.496x] | 0/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 2.035x, 2.961x, 2.033x | 2.305x | [2.033x, 2.961x] | 1/3 | avx2/avx2 | fail: CV gate |
| PF5 | streaming | 2.081x, 2.063x, 2.052x | 2.065x | [2.052x, 2.081x] | 2/3 | avx2/avx2 | fail: CV gate |
| PF6 | hot | 1.814x, 2.652x, 1.725x | 2.024x | [1.725x, 2.652x] | 2/3 | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 1.817x, 1.809x, 1.803x | 1.810x | [1.803x, 1.817x] | 2/3 | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.891x | 0.851x–0.969x | 7.940x | no | no | fail |
| streaming | 0.884x | 0.880x–0.887x | 5.872x | no | no | fail |

## Structural evidence

- L1 fused structure gate passed. Requires one group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per fused run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Interpretation

- The timing gates apply only to the measured inputs and cache modes. Check the device, actual dispatch, structure and sampling before making a performance claim.
- No exact predicate passes every frozen speed, confidence, and stability gate.
