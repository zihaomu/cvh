# cvh Pipeline · AMD EPYC 9334 · v0.1

## Method

- Included sessions 1, 2, 3.
- See each input CSV for thread count, sampling and ring frame count.
- Each CSV passed the independent scalar-oracle validation before timing.
- The CV limit is 3%. 41 of 144 implementation rows exceeded it.
- Input files
  - `benchmark/results/opencv/pipeline/stable/2026-12-29-v01/epyc-9334/pipeline-1.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-29-v01/epyc-9334/pipeline-2.csv`
  - `benchmark/results/opencv/pipeline/stable/2026-12-29-v01/epyc-9334/pipeline-3.csv`

## Predicate results

| Case | Cache | Session speedups vs OpenCV | Geomean | 95% CI | Stable sessions | Route/ISA | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| PF1 | hot | 0.446x, 0.445x, 0.446x | 0.446x | [0.445x, 0.446x] | 0/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF1 | streaming | 0.489x, 0.485x, 0.483x | 0.485x | [0.483x, 0.489x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | hot | 0.504x, 0.500x, 0.495x | 0.499x | [0.495x, 0.504x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF2 | streaming | 0.527x, 0.525x, 0.532x | 0.528x | [0.525x, 0.532x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF3 | hot | 0.962x, 0.967x, 0.965x | 0.965x | [0.962x, 0.967x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF3 | streaming | 0.990x, 1.002x, 1.019x | 1.004x | [0.990x, 1.019x] | 2/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x |
| PF4 | hot | 0.496x, 0.490x, 0.499x | 0.495x | [0.490x, 0.499x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF4 | streaming | 0.493x, 0.493x, 0.499x | 0.495x | [0.493x, 0.499x] | 1/3 | avx2/avx2 | fail: CV gate; median < 1.20x; CI lower < 1.10x; other cache mode < 0.90x |
| PF5 | hot | 1.709x, 2.484x, 2.063x | 2.061x | [1.709x, 2.484x] | 0/3 | avx2/avx2 | fail: CV gate |
| PF5 | streaming | 2.047x, 2.121x, 2.034x | 2.067x | [2.034x, 2.121x] | 0/3 | avx2/avx2 | fail: CV gate |
| PF6 | hot | 1.718x, 2.628x, 1.958x | 2.067x | [1.718x, 2.628x] | 2/3 | avx2/avx2 | fail: CV gate |
| PF6 | streaming | 1.803x, 1.791x, 1.817x | 1.804x | [1.791x, 1.817x] | 0/3 | avx2/avx2 | fail: CV gate |

## Family result

| Cache | PF1-PF6 vs OpenCV geomean | Session range | Fused vs staged geomean | Stable | No case < 0.95x | Gate |
| --- | ---: | ---: | ---: | --- | --- | --- |
| hot | 0.876x | 0.825x–0.940x | 7.592x | no | no | fail |
| streaming | 0.883x | 0.880x–0.886x | 5.604x | no | no | fail |

## Structural evidence

- L1 fused structure gate passed. Requires one group, zero full-frame intermediates, zero workspace bytes and zero planned allocations per fused run.
- OpenCV explicit temporary storage range: 301,056–6,144,000 bytes, excluding caller-owned output.

## Interpretation

- The timing gates apply only to the measured inputs and cache modes. Check the device, actual dispatch, structure and sampling before making a performance claim.
- No exact predicate passes every frozen speed, confidence, and stability gate.
