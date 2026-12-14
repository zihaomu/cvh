# Pipeline Linear general-v1 rollback report

Date: 2026-08-20  
Machine: Apple M5, arm64  
Source baseline: `8d2cb98bfbbf` plus the dirty L1–L5 candidate worktree  
Build: Release, `CVH_ENABLE_OPTIMIZATION=ON`, OpenCV compare enabled  
Candidate: `packed-f32-linear-c3-general-nchw-neon-tbl`  
Decision: rolled back from the product dispatch path

## Scope and method

The candidate consumed the prepared `C3General` descriptors for packed U8 C3
Linear Resize to F32/NCHW. Each 16-output-pixel tile used three flat-C3 blocks,
exact 3×16-byte or 4×16-byte source loads, left/right TBL selection, v1-order
horizontal and vertical FMA, the frozen U8 round/saturate boundary, exact
normalize, and direct NCHW stores. It did not contain a 640→224 shape branch.

The measurements used the standard stable sampling parameters with one thread,
both cache modes, 20 warmups, 50 iterations, 15 repeats, and a 64 MiB streaming
ring. These PF3-only CSVs are diagnostic evidence and intentionally cannot be
fed to the PF1–PF6 family reporter:

- [session 1](2026-08-20-apple-m5-linear-general-v1-session-1.csv)
- [session 2](2026-08-20-apple-m5-linear-general-v1-session-2.csv)
- [session 3](2026-08-20-apple-m5-linear-general-v1-session-3.csv)

## Correctness and dispatch evidence

Before rollback, the prototype passed 54/54 ARM Release Pipeline tests and 6/6
targeted tests in each of ARM Release, optimization OFF, and ASan/UBSan builds.
The x86_64 cross target compiled and linked. Coverage included forced
Scalar/NEON/Auto, the PF3 dimensions, padded and unaligned ROI input, TBL3/TBL4
blocks, vector boundaries, odd tails, right-row boundaries, and NHWC fallback.
All measured candidate rows reported NEON as both the actual route and observed
ISA, with zero full-frame intermediates and zero run-time allocations.

## Performance

| Session | Cache | Scalar p50 | Candidate p50 | Candidate/scalar | OpenCV p50 | Candidate/OpenCV | Candidate CV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | hot | 0.109152 ms | 0.074477 ms | 1.47× | 0.033739 ms | 0.453× | 1.07% |
| 2 | hot | 0.108420 ms | 0.074257 ms | 1.46× | 0.034200 ms | 0.461× | 0.89% |
| 3 | hot | 0.108346 ms | 0.074611 ms | 1.45× | 0.033708 ms | 0.452× | 0.71% |
| 1 | streaming | 0.113362 ms | 0.076513 ms | 1.48× | 0.035982 ms | 0.470× | 1.32% |
| 2 | streaming | 0.115097 ms | 0.075872 ms | 1.52× | 0.036276 ms | 0.478× | 1.09% |
| 3 | streaming | 0.115282 ms | 0.076066 ms | 1.52× | 0.036100 ms | 0.475× | 1.74% |

The frozen product threshold requires at least 1.20× OpenCV, approximately
0.029 ms for PF3 on this machine. General-v1 remained around 0.075–0.076 ms,
about 2.6× slower than that limit. The result was reproducible and the gap was
not sampling noise.

## Assembly attribution

Apple Clang 21 Release generated no calls inside the hot tile, but the three
flat resized blocks incurred a 48-byte stack store plus a 48-byte reload before
channel extraction. More importantly, the fixed semantic work dominated:

- about 111 executed instructions per descriptor, including the complete
  horizontal/vertical interpolation and four final conversions;
- about 469 instructions per 16-pixel tile after weighting the PF3 TBL3/TBL4
  mix;
- 12 exact vector divides plus three channel TBL operations in the post-tile
  normalize/store section.

Removing the stack round trip, branches, and all avoidable table-load overhead
cannot plausibly provide the required greater-than-2× improvement. Reciprocal
normalize, reordered interpolation, or a PF3-only shape kernel would violate
the frozen semantics or the general-path scope. Although the integer source
step repeats every seven output pixels for 640→224, the frozen float32 planner
expression does not produce one bit-identical `wx` value per phase: six of the
seven phases contain 3–7 distinct weight bit patterns. A seven-weight phase
kernel therefore cannot replace the prepared per-output weights exactly.

## Rollback

The general NEON kernel kind, predicate, executor, dispatch branch, and
general-only runtime tests were removed. The scalar product path is again used
for `C3General`. The L2 prepared general descriptor and its independent
lane/bounds tests remain because they are run-read-only infrastructure and do
not claim a general NEON product path. The proven exact-2× and exact-3× kernels
are unchanged. No performance gate or correctness tolerance was relaxed.
