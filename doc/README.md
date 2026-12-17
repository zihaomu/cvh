# cvh Documentation

`cvh` is an independent header-only C++ computer vision library. OpenCV is an
API, behavior, and performance reference; it is not the product identity or a
binary dependency of the normal cvh package.

## Getting started and release

- [P8 internal timing controls and short-call calibration](../benchmark/opencv_compare/results/2026-12-17-p8-gate/README.md)
  covers M5 self-comparisons and two Linux runners.
- [P8 ARM64 row squares and final two-platform check](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/README.md)
- [P8 row-square follow-up and cross-platform measurements](../benchmark/opencv_compare/results/2026-12-15-p8-squares/README.md)
- [P8 row reductions, masked copies, contours and a Linux regression](../benchmark/opencv_compare/results/2026-12-15-p8-rows/README.md)
- [P8 F32 scalar follow-up and Linux release and create checks](../benchmark/opencv_compare/results/2026-12-15-p8-f32/README.md)
- [P8 Core changes and the F32 regression](../benchmark/opencv_compare/results/2026-12-15-p8-core/README.md)
- [P8 Linux replication and Apple M5 timing variability](../benchmark/opencv_compare/results/2026-12-15-p8-variance/README.md)
- [P8 ARM64 and x86 retest, including the Linux rollback](../benchmark/opencv_compare/results/2026-12-14-p8-dispatch/README.md)
- [P8 review of ten recurring regressions and Pipeline stability](../benchmark/opencv_compare/results/2026-12-14-p8-residual/README.md)
- [P8 performance follow-up, case comparisons and remaining regressions](../benchmark/opencv_compare/results/2026-12-14-p8-recovery/README.md)
- [P8 candidate performance and outstanding regressions](../benchmark/opencv_compare/results/2026-12-14-p8-candidate/README.md)
- [P8 pre-fix measurements and Linux GEMM failure](../benchmark/opencv_compare/results/2026-12-14-p8/README.md)
- [Standalone C++ examples](../examples/) and [OpenCV migration](opencv-migration.md)
- [Pipeline model input tutorial](pipeline-quickstart.md)
- [Candidate checklist](release-checklist.md) and [changelog](../CHANGELOG.md)
- [Contributing](../CONTRIBUTING.md) and [security contact](../SECURITY.md)

## Current Documents

- [design.md](design.md): product direction, header-only contract, public
  targets, module boundaries, and optimization principles.
- [ci.md](ci.md): required correctness CI, x86 validation, optional product-auto
  OpenCV comparison, artifacts, and local reproduction.
- [cpu-optimization.md](cpu-optimization.md): public optimization policy,
  compile/runtime capability detection, and dispatch modes.
- [gemm-optimization.md](gemm-optimization.md): current GEMM API, numeric
  contract, ISA/UI/scalar selection, packed weights, and real thread model.
- [mat-contract-v1.md](mat-contract-v1.md): stable `cvh::Mat` behavior contract.
- [pipeline-module-design.md](pipeline-module-design.md): Supported P1 v1
  `cvh::pipe(...)` contract, ordered semantics, safe fusion, prepare/run and
  workspace contracts, model-input Recipes, and later robot
  preprocessing/postprocessing boundaries.
- [pipeline-p1-implementation-plan.md](pipeline-p1-implementation-plan.md):
  live P1 batches for execution-group planning, borrowed views, packed/YUV
  model-input fusion, ARM NEON, Recipe contracts, and performance gates.
- [pipeline-performance-proof-plan.md](pipeline-performance-proof-plan.md):
  frozen hypotheses, fair staged/OpenCV baselines, hot/streaming case matrix,
  statistical gates, and target-device evidence required before claiming a
  Pipeline performance advantage.
- [pipeline-linear-kernel-optimization-plan.md](pipeline-linear-kernel-optimization-plan.md):
  completed PF1-PF4 Linear-kernel research, prepared-block/ARM-NEON
  implementation, exact Recipe v1 constraints, performance gates, general-path
  rollback, and final support decision.
- [pipeline-fast-normalize-reciprocal-experiment-plan.md](pipeline-fast-normalize-reciprocal-experiment-plan.md):
  completed and rejected Fast Normalize v2 reciprocal experiment; records the
  numeric risks, failed stability/performance gates, rollback, and continued
  Exact-v1 product contract.
- [pipeline-normalize-reciprocal-contract-plan.md](pipeline-normalize-reciprocal-contract-plan.md):
  active single-contract migration plan: Core/Imgproc, Quantize, and geometry
  keep Exact division while Pipeline Normalize uses one prepared-reciprocal
  semantic without a public mode or separate ModelInputRecipe version.
- [Pipeline Fast Normalize v2 diagnostic evidence](../benchmark/results/internal/pipeline/stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-diagnostic-report.md):
  non-formal Apple M5 A/B evidence preserved for the rejected candidate; only
  PF5-hot passed the local benefit predicate and Fast v2 was not retained.
- [Pipeline Linear exact-kernel final evidence](../benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v5-report.md):
  metadata-validated Apple M5 PF1-PF6 report; exact Linear kernels improve the
  prior scalar path but do not pass the OpenCV predicate or family gates.
- [Pipeline Linear evidence index](../benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-evidence-index.md):
  authoritative v3 raw sessions/v5 aggregate mapping and the preserved
  diagnostic/superseded artifact record.
- [Pipeline Linear general-v1 rollback](../benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-general-v1-rollback.md):
  PF3 measurements, assembly stop-loss analysis, and the reason the general
  product dispatch was removed.
- [Pipeline P1 Supported audit](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-supported-audit.md):
  final representative packed, letterbox, U8/S8, NV12/NV21, scalar and
  observed-NEON Release evidence for the P1 support decision.
- [Pipeline P1 scalar fused baseline](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-scalar-fused-baseline.md):
  dated staged-versus-fused Release measurements and memory-plan evidence.
- [Pipeline P1 NEON candidate](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-neon-candidate.md):
  forced-scalar versus observed-NEON evidence for the first narrow predicate.
- [Pipeline P1.6 YUV/letterbox hot-path-restored candidate](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-yuv-letterbox-hotpath-restored.md):
  NV12 scalar timing, letterbox observed-NEON evidence, and the restored
  packed resize hot path.
- [Pipeline P1.6 first YUV/letterbox candidate — rejected](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-yuv-letterbox-candidate.md):
  preserved evidence for the scalar resize regression that was removed.
- [Pipeline P1.7 U8/S8 quantize scalar evidence](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-quantize-large-s8-evidence.md):
  accepted per-tensor U8/S8 direct-store performance and checksum evidence.
- [Pipeline P1.7 first quantize candidate — rejected](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-quantize-scalar.md):
  preserved evidence for the S8 scalar regression removed from the first loop.
- [opencv-core-imgproc-api-coverage.md](opencv-core-imgproc-api-coverage.md):
  pinned upstream operation-family inventory and current callable cvh subset.
- [opencv-core-imgproc-three-phase-support-plan.md](opencv-core-imgproc-three-phase-support-plan.md):
  remaining Core and Imgproc expansion roadmap.
- [opencv-ui-kernel-migration-checklist.md](opencv-ui-kernel-migration-checklist.md):
  current rules for OpenCV Universal Intrinsics and specialized ISA kernels.
- [tutorial/README.md](tutorial/README.md): bilingual Resize and Canny tutorial
  catalog plus the authoring contract for operator baselines, optimization
  steps, and reproducible OpenCV comparisons.
- [cvh-phase2-p0-operator-acceleration-plan.md](cvh-phase2-p0-operator-acceleration-plan.md):
  implementation batches, correctness gates, upstream comparisons, and live
  status for the second-stage acceleration of the 17 Phase 2-P0 operation
  families.
- [cvh-v0.1-neon-hot-kernel-acceleration-plan.md](cvh-v0.1-neon-hot-kernel-acceleration-plan.md):
  narrowly scoped direct-NEON acceleration, dispatch observability, correctness
  gates, and performance floors for packed/YUV color conversion, U8C3 bilinear
  resize, and shared 3x3 derivative kernels.
- [cvh-v0.1-resize-u8c3-fixed-point-neon-acceleration-plan.md](cvh-v0.1-resize-u8c3-fixed-point-neon-acceleration-plan.md):
  fixed-point numeric contract, flat-C3 direct-NEON kernel, correctness gates,
  and near-upstream performance closure for U8C3 bilinear resize.
- [cvh-v0.1-core-mat-native-neon-acceleration-plan.md](cvh-v0.1-core-mat-native-neon-acceleration-plan.md):
  native-NEON candidate policy, shared reduction/statistics kernels, fused
  rotate90, packed inRange, and conditional high-frequency elementwise work.
- [cvh-v0.1-release-readiness-and-next-stage-plan.md](cvh-v0.1-release-readiness-and-next-stage-plan.md):
  P7.2 onboarding, P7.3 platforms, P7.4 performance baseline, and `0.1.0`
  release gates.
- [P8 correctness and release plan](cvh-v0.1-p8-correctness-and-release-plan.md)
  tracks Resize and ROI fixes, differential tests, platform validation,
  onboarding, and delivery of v0.1.0. It also lists P9 application candidates.
- [P8 performance gate review and design](cvh-v0.1-p8-performance-gate-design.md)
  records the internal reporter checks, historical replay and boundary
  differences, and describes the remaining measurement work.

- [P8 G2a 短调用校准与分组计时](cvh-p8-g2a.md)

- [P8 G2b 历史回退识别与采集检查](cvh-p8-g2b.md)

- [P8 G2b1 Linux 配额采集兼容性](cvh-p8-g2b1.md)

- [P8 G2c 同程序对照与分组取舍](cvh-p8-g2c.md)

- [P8 G3 零块扫描与逐点差分](cvh-p8-g3.md)

- [P8 G4a 视图开销拆分与 Linux 对照](cvh-p8-g4a.md)

- [P8 G4b 共享存储的视图赋值](cvh-p8-g4b.md)

- [P8 G5a 复用输出时直接比较尺寸](cvh-p8-g5a.md)

- [P8 G5b U8 取绝对值与饱和处理](cvh-p8-g5b.md)

- [P8 G4c Linux 视图与归约复核](cvh-p8-g4c.md)

- [P8 G3b 窄行扫描的重复步长检查](cvh-p8-g3b.md)

- [P8 G5c Linux 小图与创建复验](cvh-p8-g5c.md)

- [P8 G3c 撤回 x86 扫描改动](cvh-p8-g3c.md)

- [P8 G6a 同步 Core 执行清单](cvh-p8-g6a.md)

- [P8 G6b 修订版的正确性、接入与重点性能](cvh-p8-g6b.md)

- [P8 G6c 保留首轮候选的全量失败记录](cvh-p8-g6c.md)

- [P8 G6d 连续超限项的同基准对照](cvh-p8-g6d.md)

- [P8 G6e 同一基准程序下的双基线对照](cvh-p8-g6e.md)

- [P8 G6e1 修订版隔离计时前的双平台结果](cvh-p8-g6e1.md)

- [P8 G6f 从默认构建中隔离诊断计时](cvh-p8-g6f.md)

- [P8 G6g M5 三通道重复超限复核](cvh-p8-g6g.md)

- [P8 G6h 修正 Pipeline 自动报告的结论](cvh-p8-g6h.md)

## Project Reviews

- [2026-12-14 · cvh v0.1 project review](cvh-v0.1-project-review-2026-12-14.md)
  covers release readiness, reproducible Resize and ROI differences against
  OpenCV, Pipeline performance evidence, and recommended priorities.

## Ownership Rules

| Fact | Owner |
| --- | --- |
| Public usage and current report entry | top-level `README.md` |
| Product/module/target boundary | `design.md` |
| CPU configuration and dispatch | `cpu-optimization.md` |
| GEMM implementation facts | `gemm-optimization.md` |
| Supported Pipeline API, v1 matrix, and execution contract | `pipeline-module-design.md` |
| Pipeline P1 implementation status and evidence | `pipeline-p1-implementation-plan.md` |
| Pipeline PF1-PF4 Linear-kernel optimization status | `pipeline-linear-kernel-optimization-plan.md` |
| Pipeline Fast Normalize reciprocal experiment status | `pipeline-fast-normalize-reciprocal-experiment-plan.md` |
| Pipeline Normalize single reciprocal contract rollout | `pipeline-normalize-reciprocal-contract-plan.md` |
| Supported operation families | API coverage |
| Tutorial organization and authoring contract | `tutorial/README.md` |
| Phase 2-P0 acceleration work | Phase 2-P0 operator acceleration plan |
| v0.1 direct-NEON hot-kernel work | v0.1 NEON hot-kernel acceleration plan |
| v0.1 U8C3 fixed-point resize closure | v0.1 Resize U8C3 fixed-point NEON acceleration plan |
| v0.1 Core/Mat native-NEON acceleration | v0.1 Core/Mat native-NEON acceleration plan |
| Unfinished release work | release-readiness plan |
| P8 execution batches and evidence | `cvh-v0.1-p8-correctness-and-release-plan.md` |
| Test status | `test/ci/header_gate_expectations.json` and upstream manifests |
| Performance numbers | dated benchmark report plus CSV/metadata |

Git history is the default archive for completed rollout logs. A restored
historical record must be explicitly labeled and must not become the owner of
current product facts.

## Maintenance Rules

- Documents describe current behavior or unfinished work. Git history retains
  completed implementation and acceptance records.
- Local paths use portable placeholders.
- Dated benchmark reports are immutable artifacts; corrections require a new
  dated report.
- New benchmark reports are written in English.
- Public claims must trace to code, tests, or report metadata.
- Add, remove, or rename a document and this index in the same change.
- Run `scripts/check_docs.sh` before committing documentation changes.
