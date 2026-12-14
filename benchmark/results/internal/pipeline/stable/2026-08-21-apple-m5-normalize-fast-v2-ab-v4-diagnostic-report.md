# Normalize Fast v2 A/B — Apple M5 (diagnostic)

- Evidence class: **diagnostic**
- Sessions: `1, 2, 3`
- Metadata gate: **pass**
- Performance gate: **fail**
- Assembly gate: **external_required** (Fast hot-loop symbol audit must prove no `FDIV`)
- Exact regression gate: **external_required** (current Exact-v1 must remain within 2% of a traceable pre-experiment Exact baseline)
- Retention decision: **diagnostic_only**

This report compares only Exact-v1 and Fast-v2 inside cvh. It is not an OpenCV comparison and cannot replace canonical schema-v3 evidence.

| Case | Cache | Median | Paired 95% CI | Floor >=0.98 | Benefit >=1.10 / CI >=1.05 | Max CV | Max abs delta | Max ULP | Bitwise changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PF1 | hot | 1.029x | [1.028, 1.029] | pass | fail | 10.736% | 2.384e-07 | 1 | 334021 |
| PF1 | streaming | 1.028x | [1.028, 1.029] | pass | fail | 3.491% | 2.384e-07 | 1 | 334021 |
| PF2 | hot | 1.029x | [1.008, 1.031] | pass | fail | 5.086% | 2.384e-07 | 1 | 341051 |
| PF2 | streaming | 1.024x | [0.989, 1.029] | pass | fail | 1.593% | 2.384e-07 | 1 | 341051 |
| PF3 | hot | 0.999x | [0.987, 1.001] | pass | fail | 1.981% | 2.384e-07 | 1 | 41188 |
| PF3 | streaming | 0.999x | [0.994, 1.001] | pass | fail | 1.622% | 2.384e-07 | 1 | 41188 |
| PF4 | hot | 1.027x | [1.027, 1.028] | pass | fail | 0.303% | 2.384e-07 | 1 | 334021 |
| PF4 | streaming | 1.026x | [1.026, 1.026] | pass | fail | 0.488% | 2.384e-07 | 1 | 334021 |
| PF5 | hot | 1.127x | [1.122, 1.133] | pass | pass | 1.446% | 2.384e-07 | 1 | 342312 |
| PF5 | streaming | 1.097x | [1.093, 1.108] | pass | fail | 8.602% | 2.384e-07 | 1 | 342312 |
| PF6 | hot | 1.019x | [1.018, 1.021] | pass | fail | 1.754% | 2.384e-07 | 1 | 371875 |
| PF6 | streaming | 0.995x | [0.993, 0.998] | pass | fail | 3.070% | 2.384e-07 | 1 | 371875 |

The paired CI uses 10,000 deterministic bootstrap resamples of per-session Exact-p50/Fast-p50 ratios.
PF3 is the scalar LUT-prologue negative control and only has the 0.98 retention floor. Each positive case must pass the benefit gate in at least one cache mode; its other cache mode must pass the retention floor.

Diagnostic mode may use partial cases or short sampling. Its performance gate cannot close R5 even when individual rows look positive.
