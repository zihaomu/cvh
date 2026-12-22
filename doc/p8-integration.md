# P8 selective integration

The [P8 plan and full evidence](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-v0.1-p8-correctness-and-release-plan.md) remain pinned at `0dabec7`.
Start from `8d2cb98` and review correctness, Core, video and geometry, filters,
and prepared model input in dependency order. Each section records one patch.
The PRs carry the review verdict and CI results for each revision.

Each merge requires an independent review of the final diff and passing
platform, header, sanitizer, upstream and consumer checks. Preserve scalar
fallbacks, numeric tolerances, checksums and the exact test inventories.
Keep raw runs, discarded variants and experimental tooling in the archive.
The [G47 performance gates](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-p8-g47.md)
remain open. These patches do not authorize a release.

## 1. Correctness and platform coverage

Preserve parent geometry for nested views and isolated filters. Share the
F32 sampling rule between Resize and Pipeline, clamp extrapolated U8 weights,
and cover implicit scales, padded morphology, BT.601, integer normalization,
x86 extrema and long GEMM reductions. Sources include `1d448e7`, `8a77ed7`,
`107e6e5`, `0216f4a`, `554e825`, `3b13076` and `bb1364a`.

Review caught a U8 min-max tie where rounding an intermediate product
changes 26 to 25. Compare 17- and 256-byte inputs directly with OpenCV
to cover both the scalar conversion and the lookup table. The independent
Pipeline reference also replicates the upper and left edges.

Run `./scripts/ci_headers_all.sh` and `./scripts/ci_x86_correctness.sh`.
The [CI matrix](ci.md) also checks the pinned OpenCV reference with
optimization on and off, installed packages and standalone examples.
