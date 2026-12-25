# P11 paired performance checks · 2026-12-25

**Release still blocked.** Exit 1 records measured misses and exit 2
indicates invalid evidence. The limit applies separately to each
comparison. Three or more pairs that all exceed the limit identify a
case for investigation. They do not establish a cause by themselves.

## Same-binary controls

Each host ran two independent processes with the exact same executable
in each pair. The Core runs used the frozen [P11 harness](https://github.com/zihaomu/cvh/commit/5313fc211f292899957a362a2f67ade99303a779)
for direct comparison with the [previous review](../2026-12-25-p11-regressions/README.md).
The Imgproc control exercised the new [paired runner](https://github.com/zihaomu/cvh/commit/996b8078b75dbcd3fb3e157e87dc2f56db3ff7df)
with `--control --profile stable --suite imgproc --pairs 3`.

| Host and suite | Comparisons | Over 8% by pair | Over 8% total | In all three pairs |
| --- | ---: | ---: | ---: | ---: |
| [M5 Core](apple-m5/control/) | 2,148 | 30 / 79 / 275 | 384 | 2 |
| [EPYC Core](epyc-9334/control/) | 2,148 | 30 / 19 / 12 | 61 | 1 |
| [M5 Imgproc](apple-m5/imgproc-control/) | 612 | 20 / 17 / 34 | 71 | 1 |

All controls kept case identities, dispatch and output checksums stable.
Even with identical instructions, M5 `hasNonZero` and `reduce` and EPYC
wide GEMM exceeded the limit in all three Core pairs. F32 gray-to-BGR exceeded it in all
three M5 Imgproc pairs. A control failure
calls for a quieter host or an independent build before attributing the
effect to a code change. It never cancels a failure in a version comparison.

## Retained Core

All three [M5 runs](apple-m5/retained/) on `996b807` recorded 76 matching
output checksums and NEON routes. [66 cases](apple-m5/retained/stability.en.md)
exceeded 5% spread, measured as (max − min) / min across three cvh times.
The shared machine cannot establish isolated ARM64 stability. OpenCV
`d48bf69` had the same local `.gitignore` change as the [full comparison](../README.md#builds-and-reproduction).
Paths and host labels in the metadata are relative or normalized.

## Replay

Use Bash at the repository root. Set `host`, `group`, `suite` and `pairs`
to the desired row. Use `--control` only for same-binary comparisons.
Internal runs use single-thread Release builds with optimization enabled,
two warmups and five samples of 20 calls each. The updated Imgproc harness
batches 4,096 calls for `IS_CONTOUR_CONVEX`. The hosts used Apple Clang 21
on M5 and GCC 13.3 on EPYC 9334, with Linux processes pinned to CPU 24.

```bash
root=benchmark/opencv_compare/results/2026-12-25-p11-gates
host=apple-m5
group=control
suite=core_mat
pairs=3
d="$root/$host/$group"
options=(--control)
for ((i=1; i<=pairs; ++i)); do
  options+=(--baseline "$d/${suite}_s${i}_baseline.csv"
            --current "$d/${suite}_s${i}_current.csv")
done
out=$(mktemp -d)
python3 -B benchmark/common/benchmark_report.py internal --stable \
  --suite "$suite" "${options[@]}" --output-md "$out/report.md" --output-json "$out/report.json"
python3 -B benchmark/opencv_compare/csv_to_markdown.py \
  --retained-runs "$root/apple-m5/retained" --output "$out/stability.en.md"
```
