# CPU Optimization Configuration And Dispatch

## 1. Public Configuration

`CVH_ENABLE_OPTIMIZATION` is the only public CPU optimization policy switch:

```cmake
option(CVH_ENABLE_OPTIMIZATION
       "Enable validated CPU optimization paths in cvh headers"
       ON)
```

The equivalent direct-include definition is:

```cpp
#define CVH_ENABLE_OPTIMIZATION 0
#include <cvh/cvh.h>
```

The value must be consistently `0` or `1` across every translation unit in a
program.

| Value | Behavior |
| --- | --- |
| `1` | Compile accepted OpenCV UI and architecture-specific paths, with scalar fallback |
| `0` | Compile scalar paths only |

Consumers do not configure individual NEON, AVX2, or OpenCV UI macros.

## 2. CMake Targets

`cvh::headers` carries the optimization policy. It does not select a fixed ISA
target and does not produce a library binary.

```cmake
target_link_libraries(app PRIVATE cvh::headers)
```

`cvh::highgui` depends on `cvh::headers`, so it inherits the same CPU policy
while additionally propagating platform GUI link dependencies.

## 3. Internal Compile Capabilities

Compile capability is detected in headers and is not consumer configuration:

| Internal result | Meaning |
| --- | --- |
| `CVH_DETAIL_HAVE_OPENCV_UI` | Vendored OpenCV Universal Intrinsics may be used |
| `CVH_DETAIL_HAVE_NEON_KERNEL` | AArch64 NEON specialized kernels compile in this translation unit |
| `CVH_DETAIL_HAVE_AVX2_KERNEL` | x86 AVX2/FMA specialized kernels compile in this translation unit |
| `CVH_DETAIL_HAVE_GEMM_SME` | Apple Clang can compile the macOS ARM64 SME GEMM kernel |

NEON capability requires an AArch64/ARM64 NEON compilation environment. For
Clang and GCC on x86, AVX2/FMA kernels use a function target attribute, allowing
the surrounding translation unit to keep its normal baseline ISA. MSVC requires
an AVX2-enabled compilation unit.

## 4. Runtime Capabilities

- AArch64 Advanced SIMD is treated as available when the specialized NEON
  kernel compiled.
- x86 AVX2/FMA checks CPU support and operating-system vector-state support
  before execution.
- GEMM checks SME support and the streaming vector length before selecting
  the Apple SME path. When a specialized kernel cannot run, selection
  continues through the other eligible paths.

Runtime detection does not change the public ABI because all implementations
are inline header code.

## 5. Dispatch Modes

The internal dispatch control supports:

| Mode | Intended use |
| --- | --- |
| `Auto` | Normal product execution |
| `ScalarOnly` | Correctness and fallback diagnostics |
| `OpenCVUIOnly` | UI-only tests and comparison diagnostics |
| `NeonOnly` | Forced NEON correctness tests |
| `Avx2Only` | Forced AVX2/FMA correctness tests |

Forced modes are test and benchmark controls. They are not build products and
must not become public CMake targets.

The observable dispatch tags are:

```text
scalar
opencv_ui
neon
avx2
sme
```

## 6. Auto Selection

Each operator owns its shape, type, alignment, and workload gates. The general
selection order is:

```text
accepted specialized ISA kernel
    -> accepted OpenCV Universal Intrinsics kernel
    -> scalar implementation
```

An operator without a specialized ISA kernel can still use OpenCV UI. An
operator without either optimized path remains a valid scalar implementation.
Optimization availability must never change public API availability.

## 7. Selected CPU paths

The following examples describe Auto dispatch. Each kernel also checks
its own inputs and runtime capabilities. Fallbacks remain available.

| Public operator | Inputs | Apple/AArch64 | x86 |
| --- | --- | --- | --- |
| [`gemm`](gemm-optimization.md) | Eligible FP32 NN/NT and packed B | NEON, plus SME for selected FP32 NN tiles on macOS | AVX2/FMA on eligible FP32 shapes |
| `cvtColor` packed U8 | Channel reordering, adding or dropping alpha, gray conversions | NEON shuffles and gray expansion, UI for BGR/RGB to gray | AVX2 for eligible BGR to RGB or BGRA shuffles |
| `cvtColor` YUV U8 | Interleaved, planar, semi-planar and packed formats with format-specific size requirements | NEON on selected YUV444, YUV420 and YUV422 conversions | AVX2 on eligible planar and semi-planar YUV420 decodes, UI on BGR to interleaved YUV |
| `resize` | U8 C3 `INTER_LINEAR` | NEON averaging at 0.5×, fixed Q16/Q8 at floor(0.75×), float table lookup for other eligible sizes | Q11 at floor(0.75×), AVX2 for eligible windows and a scalar tail |
| [Pipeline](pipeline-module-design.md) | Packed U8 to F32 model inputs | NEON on eligible Nearest and Linear chains | AVX2 on eligible Nearest and Linear chains |
| `Sobel` / `Scharr` | 3x3 U8 C1/C3/C4 to S16/F32, first derivative in one axis, scale 1, delta 0, replicate/reflect101 border, workload `>=256` | shared direct NEON three-row interior; scalar border and overlapping NEON tail | existing UI/scalar route |
| `spatialGradient` | U8C1, replicate/reflect101 border, pixels `>=256` | shared direct NEON three-row kernel emits dx/dy together | existing UI/scalar route |
| `reduce` | 2D F32C1 to F32C1, axis 0/1, SUM/AVG/SUM2, at least 4 columns | axis 0 streams four source rows at a time into 256-row F32 blocks, then uses F64 merge and an F64 exceptional-value fallback; axis 1 uses direct F64 multi-accumulators | existing UI/scalar route |
| `norm` / `normalize` | unmasked F32C1 INF/L1/L2, single/diff norm, at least 4 values per row; normalize keeps F32 output | four-stream NEON reduction with stable F64 merge/fallback; normalize also uses a four-stream F64-scale NEON apply pass | existing UI/scalar route |
| `meanStdDev` | unmasked F32C3, at least 4 pixels per row | two-pass deinterleaved NEON load with centered F64 variance accumulation | existing UI/scalar route |
| `inRange` | U8C1/C3/C4 with scalar lower/upper bounds, at least 16 pixels per row | inclusive NEON compare; C3/C4 use deinterleaved loads and channel-mask reduction; scalar tail | existing UI/scalar route |

The [Resize tutorial](tutorial/how_to_speedup_resize/README.md) explains
the ARM fixed-point algorithm. Both architectures use their own matching
scalar reference. Keep the OpenCV tolerance and the byte-exact comparison
between optimized and scalar outputs for each fixed-point path.

See [P10](p10-performance.md) for the measured inputs. U8 C3 blending and
the x86 rolling box mean use Universal Intrinsics. F32 affine translation
can reduce work with a scalar scanline loop. The dispatch tag alone does
not identify the algorithm.

### Stability check

In the August Core/Mat audit, 69 of 76 retained NEON cases met the
three-run latency spread limit of 5%. Six odd-ROI `norm` cases and one
odd-ROI L1 `normalize` case exceeded it. To close this check, repeat
[`CORE_MAT_NEON_RETAINED`](../benchmark/opencv_compare/README.md) on an
isolated ARM64 host. Run three single-thread Release sessions with
`--profile stable --warmup 5 --iters 100 --repeats 5`, retaining all 76
cases, checksums and observed routes in each run.

In the [P11 follow-up](../benchmark/opencv_compare/results/2026-12-25-p11-regressions/README.md#apple-m5-retained-core-cases),
70 cases exceeded 5% on the first pass and 40 on a separate three-run set
after a cooldown. The [per-case checksum rerun](../benchmark/opencv_compare/results/2026-12-25-p11-gates/README.md#retained-core)
matched the checksums and paths for every case, with 66 above the spread
limit. The [December 27 rerun](../benchmark/opencv_compare/results/2026-12-27-product-auto/retained/stability.en.md)
had 35 cases above the limit. In the [v0.1 rerun](../benchmark/opencv_compare/results/2026-12-29-product-auto/retained/stability.en.md)
all 76 cases kept matching checksums and observed NEON paths. Of those,
46 exceeded the 5% spread limit. These runs used the shared M5. The
isolated check remains open.

## 8. OpenCV Comparison Policy

The optional OpenCV comparison defaults to product `Auto` dispatch so eligible
specialized SME, NEON and AVX2 kernels are measured before OpenCV UI and scalar
fallbacks. Diagnostic `cvh_ui` runs force `OpenCVUIOnly` and exclude all direct ISA kernels.
The `cvh_scalar` runs reject every accelerated dispatch. All modes use the
same public target and report the actual per-case dispatch tag.

## 9. Source Ownership

| Area | Source |
| --- | --- |
| Public policy | `include/cvh/detail/config.h` |
| Compile capability | `include/cvh/core/detail/isa_intrinsics.hpp` |
| Runtime CPU capability | `include/cvh/core/detail/cpu_features.hpp` |
| Forced mode and dispatch tags | `include/cvh/core/detail/dispatch_control.h` |
| OpenCV UI facade | `include/cvh/core/simd/opencv_ui.h` |
| Core reduction/statistics NEON | `include/cvh/core/detail/reduction_neon.hpp` |
| Core packed inRange NEON | `include/cvh/core/detail/inrange_neon.hpp` |
| U8 C3 fixed-point resize | [`resize_fixed_u8c3.hpp`](../include/cvh/imgproc/detail/resize_fixed_u8c3.hpp) |
| Pipeline selection | [`planner.hpp`](../include/cvh/pipeline/detail/planner.hpp) |
| CMake propagation | `CMakeLists.txt` |

## 10. Validation

Required checks include:

- optimized full test suite;
- optimization-disabled compile/runtime smoke;
- forced UI, NEON, AVX2, and scalar correctness where applicable;
- install-tree consumer and multi-translation-unit ODR tests;
- real x86 runtime checks before claiming AVX2/FMA coverage;
- product-auto comparison ISA observation and forced UI/scalar tag validation.

The canonical required command is:

```bash
./scripts/ci_headers_all.sh
```
