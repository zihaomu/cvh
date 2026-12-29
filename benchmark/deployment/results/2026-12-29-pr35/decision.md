# P12.8.4 · PR #35 stays in draft

**Both hosts returned `block`.** The predeclared set covers 11 variants
and all 17 available shapes of those variants. In the default links
no target had a six-round B/A median above 1.08. Individual target
pairs still failed the [existing review](../../../readme.md#性能优化的合入裁决).
These are threshold misses. They do not establish 12 or 13 persistent
algorithm regressions.

The [compile savings](../2026-12-28-gcc-inlining/README.md) still
apply to the reviewed headers. GCC took 1.52 s for basic_op.h and
2.62 s for fixed BGR to RGB, down from 5.03 s and 7.18 s. There are
no new product changes in the P12.8 commits on this branch.
The [Core review](core.md) and [repair experiments](repairs.md) are
separate from the Imgproc review. Keep the draft open for further work.
There is no release approval.

## Correctness and review boundary

The exact product at 1125fa8 passed [CI](https://github.com/zihaomu/cvh/actions/runs/52332816115)
and [Linux ARM64](https://github.com/zihaomu/cvh/actions/runs/52332816056).
The [prior checks](../2026-12-28-gcc-inlining/README.md) include
both optimization modes, 48 OpenCV contract tests per host, and
M5 header, ODR, Core and Imgproc checks. An independent static
review found no code blocker in #35 or the separate U8 draft
[#37](https://github.com/zihaomu/cvh/pull/37). Both PRs retain
their own performance findings. The linked PRs track CI for new
commits and the final independent evidence review.

## Imgproc, one thread

The [builds and profile](README.md) are identical across the original
and repeat on each host. A and C run the same baseline binary.
B runs the draft. Each series covers all six A/B/C orders. No kernel
route change was recorded. An unknown ISA field remains unknown.

| Host | Series | All B/A over 1.08 | All C/A over 1.08 | Target B/A over 1.08 |
| --- | --- | ---: | ---: | ---: |
| M5 | Original | 197/1,224 | 201/1,224 | 20/102 |
| M5 | Repeat | 117/1,224 | 74/1,224 | 5/102 |
| EPYC | Original | 36/1,224 | 22/1,224 | 7/102 |
| EPYC | Repeat | 33/1,224 | 32/1,224 | 4/102 |

Across both series and all measured links the tool flagged
12/17 M5 and 13/17 EPYC targets as `target_loss`. The four EPYC
relative shifts contributed 7/408 target misses. The largest default
target median across either series was 1.065 on M5 and 1.028 on EPYC.
No EPYC target failed more than once per six default pairs in
either series. Even with all unrelated cases set aside the target
misses prevent approval.

[All M5 cases](apple-m5/review.csv) · [M5 repeat](apple-m5/imgproc-repeat.zip)
· [All EPYC cases](epyc-9334/review.csv) · [EPYC repeat](epyc-9334/imgproc-repeat.zip)

The CSV files list the paired medians, worst default B/A, every
over-limit round, control scatter and the decision for all 204 cases.
B/C is included for the targets. L0 through L48 apply to EPYC only.
The second placement column uses the independent position repeat
with the same two full suites. Each reason is the highest-priority
finding for the case.

## Repeat of both EPYC Resize experiments

These two cases fall outside the product targets. Their default B/A
ratios exceeded 1.08 in all 12 comparisons each.

| F32 C1, 640×480 | Original | Repeat | Restored again | Reversed again |
| --- | ---: | ---: | ---: | ---: |
| Nearest | 1.554 | 1.558 | 1.535 | 0.652 |
| Nearest exact | 1.579 | 1.588 | 1.569 | 0.631 |

The [second 180 samples](epyc-9334/resize-repeat.zip) reproduce
the sign reversal with unchanged instructions. Round 2 had reverse
control scatter at X for nearest. For nearest exact, C/A at 0x8bc0
and reverse scatter at 0x8ba0 also failed in round 2. Both second
matched checks failed. With the first experiment the review reports
`larger_than_reproduced` for nearest and `placement_unproven` for
nearest exact. With the second it reports `placement_unproven` for
both. Preserve the position evidence and all failures. No waiver.

## Replay

Run from this directory. Each review returns 1 for the recorded
decision. Invalid input returns 2. The first and second experiments
are kept in separate JSON reports.

```sh
set -eu
work=$(mktemp -d)
for host in apple-m5 epyc-9334; do
    ref=../2026-12-28-gcc-inlining/$host
    dst=$work/$host
    mkdir -p "$dst"
    unzip -q "$ref/runtime-raw.zip" -d "$dst/first"
    unzip -q "$host/imgproc-repeat.zip" -d "$dst"
    set -- --runs "$dst/first" --repeat "$dst/p128-repeat" \
        --target CVTCOLOR/BGR2RGB_U8 --target CVTCOLOR/BGR2RGB_F32 \
        --target CVTCOLOR/BGR2GRAY_U8 --target CVTCOLOR/BGR2GRAY_F32 \
        --target CVTCOLOR/BGR2YUV_U8 --target CVTCOLOR/YUV2BGR_U8 \
        --target CVTCOLOR_TWO_PLANE/NV12_TO_BGR \
        --target CVTCOLOR_TWO_PLANE/NV21_TO_RGB \
        --target GAUSSIANBLUR/3x3_F32C1 --target GAUSSIANBLUR/3x3_F32C3 \
        --target GAUSSIANBLUR/3x3_F32C4
    if [ "$host" = epyc-9334 ]; then
        unzip -q "$ref/layout-raw.zip" -d "$dst/links"
        unzip -q "$host/resize.zip" -d "$dst"
        unzip -q "$host/resize-repeat.zip" -d "$dst"
        set -- "$@" --layout "$dst/links"
        python3 -B ../../../internal/merge_review.py "$@" \
            --placement "$dst/nearest-repeat" --placement "$dst/exact-repeat" \
            --output "$dst/second.json" || test "$?" = 1
        set -- "$@" --placement "$dst/nearest" --placement "$dst/exact"
    fi
    python3 -B ../../../internal/merge_review.py "$@" \
        --output "$dst/review.json" || test "$?" = 1
done
```
