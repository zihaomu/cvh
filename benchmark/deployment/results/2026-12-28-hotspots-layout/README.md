# Why the compile-time candidate remains in draft

**Moving the linked code did not restore five Imgproc cases.** On the
EPYC 9334, two interleaved YUV conversions and three F32 Gaussian blur
cases exceeded the 8% limit in each of 24 matched pairs. Keep
[PR #35](https://github.com/zihaomu/cvh/pull/35) separate from main.
The [initial comparison](../2026-12-28-hotspots/README.md) records the
compiler savings, both hosts and the 13 repeated EPYC Core losses.
This follow-up covers Imgproc only.

## Relinking the same objects

Use the original GCC 13.3 Release objects from `07e5882` and `a093bcf`.
The original executable hashes match the initial EPYC
[timing metadata](../2026-12-28-hotspots/epyc-9334/internal-timing.json).
The [layout runner](../../../internal/gcc_layout.py) reproduced those
executables byte for byte and checked four distinct entry positions modulo
64 for each probe. It rotated the order of the builds and positions, using
CPU 24, one thread, two warmups, 20 iterations and five repeats.
There were 325 misses across 4,896 comparisons. The runner returned 1.
The six swap and three-channel grayscale cases had zero misses in 144
comparisons. Reported dispatch and route notes remained stable.

Each cell in the four position columns counts misses in six rounds. L0 is
the original link. The other numbers indicate padding bytes. The balanced
ratio divides the median of the four candidate medians by its baseline
counterpart. All seven rows use 640×480 images.

| Operation | L0 | L16 | L32 | L64 | Balanced ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGR → YUV U8 | 6 | 6 | 6 | 6 | 1.289 |
| YUV → BGR U8 | 6 | 6 | 6 | 6 | 1.336 |
| Gaussian F32 C1 | 6 | 6 | 6 | 6 | 1.617 |
| Gaussian F32 C3 | 6 | 6 | 6 | 6 | 1.681 |
| Gaussian F32 C4 | 6 | 6 | 6 | 6 | 1.698 |
| Nearest resize F32 C4 | 5 | 0 | 0 | 0 | 1.001 |
| Nearest exact resize F32 C4 | 6 | 0 | 0 | 0 | 1.001 |

The two resize cases remain unresolved. The change across positions
alone cannot identify the responsible function. The frozen Gaussian
case names begin with `3x3`. The [driver](../../../imgproc_header_benchmark.cpp)
actually calls `Size(5, 5)`, and the observed route was `gauss5x5_ring_f32`.
The study kept the frozen case names and original checksums.

[Summary](layout.csv) · [Manifest](layout.meta.json) · [Raw inputs](layout-raw.zip)

To replay from this folder, extract the archive into a new directory
and use the same driver. The expected exit code for this data is 1.

```sh
unzip -q layout-raw.zip -d raw
python3 -B ../../../internal/gcc_layout.py --driver internal --replay raw --output replay
cmp layout.csv replay/layout.csv
cmp layout.meta.json replay/layout.meta.json
```

## Building each change separately

Start from the same baseline and replace just the four Imgproc headers
for the color-only build or the three Core headers for the core-only
build. The color-only headers match `26c9769`. The core-only headers apply
the Core diff from `26c9769` to `a093bcf` on top of the baseline.
Use the identical Release configuration, thread count, pinned CPU and
sampling settings. Rotate baseline, color-only and core-only once per
round so each build runs first, second and last. Validate all 204 comparable
cases against the original inputs, checksums and routes.

The numbers are medians of three paired time ratios to baseline.
These shorter runs diagnose which changes reproduce a loss. They do
not replace the six-round checks.

| Operation | Color only | Core only |
| --- | ---: | ---: |
| BGR → YUV U8 | 0.999 | 1.290 |
| YUV → BGR U8 | 1.334 | 1.337 |
| Gaussian F32 C1 | 1.605 | 1.591 |
| Gaussian F32 C3 | 1.671 | 1.666 |
| Gaussian F32 C4 | 1.654 | 1.652 |

The color change alone reproduced four of the five persistent losses,
and the Core change alone reproduced all five in this benchmark.
Neither isolated patch qualifies for acceptance on this evidence.

[Summary](isolation.csv) · [Manifest and binary hashes](isolation.meta.json) · [Raw inputs](isolation-raw.zip)

## What GCC generated

The [symbol and call-site inventory](calls.csv) compares the four
executables using `nm -S` and `objdump -d --disassemble=SYMBOL`. It
counts static call instructions. A count does not measure dynamic call
frequency. Recompiling the baseline and combined benchmark with
`-fopt-info-inline` yielded the same object bytes as the timed builds.

- In the original binary, GCC inlined constant-propagated transforms
  into both U8 row functions. In the combined binary each row function
  contains a direct call to `yuv_ui::transform`. The color-only build
  retained the inlined BGR→YUV path. The core-only build had both calls.
- The F32 Gaussian entry had zero direct calls to its second lambda in
  the baseline and three such sites in each changed build. No Gaussian
  kernel source changed.
- These code generation changes coincide with the losses. The data
  cannot isolate the cost of any individual call. A targeted follow-up
  can test constant propagation in the interleaved converter without
  imposing global compiler options. Keep the Core and Gaussian findings
  open and retain the original performance threshold.
