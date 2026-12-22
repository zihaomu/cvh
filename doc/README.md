# cvh Documentation

`cvh` is an independent header-only C++ computer vision library. OpenCV is an
API, behavior, and performance reference; it is not the product identity or a
binary dependency of the normal cvh package.

## Getting started and release

- [P8 image operators and normal sampling](../benchmark/opencv_compare/results/2026-12-22-p8-simd/README.md)
  compares c0e16e0 with 1a48656 on Apple M5 and AMD EPYC 9V45.
  The [G47 review](cvh-p8-g47.md) covers NEON transposition and interpolation,
  Sobel, normal sampling, GEMM and Pipeline working sets.
- [P8 matrix and image operations](../benchmark/opencv_compare/results/2026-12-22-p8-layout/README.md)
  compares fd29f29 with e2cea97 on Apple M5 and AMD EPYC 9V45.
  The [G40 review](cvh-p8-g40.md) covers Linux filter controls, GEMM,
  transpose performance and Pipeline stability.
- [P8 pixel operations and PF6](../benchmark/opencv_compare/results/2026-12-21-p8-pixel/README.md)
  covers a2e1c7f on Apple M5 and AMD EPYC 9V45. The [G35 review](cvh-p8-g35.md)
  includes the performance gates, repeated controls and remaining bottlenecks.
- [P8 filters and input](../benchmark/opencv_compare/results/2026-12-21-p8-filters/README.md)
  covers 3e5687b on Apple M5 and Intel Xeon Platinum 8573C. The [G29 review](cvh-p8-g29.md)
  explains the remaining regressions and Pipeline stability results.
- [P8 geometry, video and preprocessing](../benchmark/opencv_compare/results/2026-12-18-p8-video/README.md)
  covers aca6f66 on Apple M5 and EPYC 9V74 with independent timing controls.
- [P8 operator and Pipeline measurements](../benchmark/opencv_compare/results/2026-12-18-p8-five/README.md)
  cover 8b100a2 on Apple M5, Xeon 6973P-C and the two historical EPYC controls.

- [P8 Core follow-up and the two-platform gate decision](../benchmark/opencv_compare/results/2026-12-17-p8-followup/README.md)
  covers the 6117e29 candidate, remaining regressions and corrected Pipeline reports.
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
  differences, and links the implemented measurement protocol.

### P8 performance work log

Each step has its own commit and experiment record. The last row links to the history of the final decision.

| Step | Commit |
| --- | --- |
| [P8 G2a 短调用校准与分组计时](cvh-p8-g2a.md) | [e6c3db5](https://github.com/zihaomu/cvh/commit/e6c3db546d61344fd61fa06dbc69c2f19e10734e) |
| [P8 G2b 历史回退识别与采集检查](cvh-p8-g2b.md) | [1e917b1](https://github.com/zihaomu/cvh/commit/1e917b11d9827ffd25637e17c51eb9b69e0caa8a) |
| [P8 G2b1 Linux 配额采集兼容性](cvh-p8-g2b1.md) | [75122a7](https://github.com/zihaomu/cvh/commit/75122a76cf9a12ea3125560235fd53b429fc798d) |
| [P8 G2c 同程序对照与分组取舍](cvh-p8-g2c.md) | [09c0274](https://github.com/zihaomu/cvh/commit/09c02745b792aec0860f6f202f764a53d23aeb00) |
| [P8 G3 零块扫描与逐点差分](cvh-p8-g3.md) | [d0927ce](https://github.com/zihaomu/cvh/commit/d0927cec52db4e903d6b1320d90846b6e469a9ea) |
| [P8 G4a 视图开销拆分与 Linux 对照](cvh-p8-g4a.md) | [a1e8dfe](https://github.com/zihaomu/cvh/commit/a1e8dfe9ea26250020c620d9c3f8622b8fe1dbeb) |
| [P8 G4b 共享存储的视图赋值](cvh-p8-g4b.md) | [6b3fc24](https://github.com/zihaomu/cvh/commit/6b3fc2431138cfaa4c04bf5ff2411c7d31e503d0) |
| [P8 G5a 复用输出时直接比较尺寸](cvh-p8-g5a.md) | [8e9b252](https://github.com/zihaomu/cvh/commit/8e9b252c34fcbec755d71f206e0c6310bad8e9ee) |
| [P8 G5b U8 取绝对值与饱和处理](cvh-p8-g5b.md) | [eac43e5](https://github.com/zihaomu/cvh/commit/eac43e5b6a7df13f7a01820c3fcb7fc91d65e5df) |
| [P8 G4c Linux 视图与归约复核](cvh-p8-g4c.md) | [3529e35](https://github.com/zihaomu/cvh/commit/3529e3525a1aa08f2562fd9a58f18ec9756d2d94) |
| [P8 G3b 窄行扫描的重复步长检查](cvh-p8-g3b.md) | [c221798](https://github.com/zihaomu/cvh/commit/c2217983b3d0bb724c6e6e0c0d68adae7287ce6e) |
| [P8 G5c Linux 小图与创建复验](cvh-p8-g5c.md) | [190c3b5](https://github.com/zihaomu/cvh/commit/190c3b55e9ae65a1dfc861f21361a4342ba0478c) |
| [P8 G3c 撤回 x86 扫描改动](cvh-p8-g3c.md) | [7040e28](https://github.com/zihaomu/cvh/commit/7040e282de9bc79eeb7238676467f12172df0dcd) |
| [P8 G6a 同步 Core 执行清单](cvh-p8-g6a.md) | [bdaf04f](https://github.com/zihaomu/cvh/commit/bdaf04f9075dd4b9ea312034cde15757f986c7fe) |
| [P8 G6b 修订版的正确性、接入与重点性能](cvh-p8-g6b.md) | [7380ca1](https://github.com/zihaomu/cvh/commit/7380ca16326f52d525bc6b5dc1e71bff288ca706) |
| [P8 G6c 保留首轮候选的全量失败记录](cvh-p8-g6c.md) | [928bb69](https://github.com/zihaomu/cvh/commit/928bb69d2f0d2e4d629c04a2259c426c2bb4a93e) |
| [P8 G6d 连续超限项的同基准对照](cvh-p8-g6d.md) | [b7b7861](https://github.com/zihaomu/cvh/commit/b7b786135d3b5298a487034634213e05ca664f78) |
| [P8 G6e 同一基准程序下的双基线对照](cvh-p8-g6e.md) | [a51ff25](https://github.com/zihaomu/cvh/commit/a51ff25b0024a1b8bb58afdf8ed81d38614c24df) |
| [P8 G6e1 修订版隔离计时前的双平台结果](cvh-p8-g6e1.md) | [345944c](https://github.com/zihaomu/cvh/commit/345944c83c5de999d5faae01d80e8e069ee66fd2) |
| [P8 G6f 从默认构建中隔离诊断计时](cvh-p8-g6f.md) | [6117e29](https://github.com/zihaomu/cvh/commit/6117e2916ea59bb0c3d639b0d9d76be572a752e2) |
| [P8 G6g M5 三通道重复超限复核](cvh-p8-g6g.md) | [ed3e124](https://github.com/zihaomu/cvh/commit/ed3e124e8111911c1d4c245f1498354cfea7c953) |
| [P8 G6h 修正 Pipeline 自动报告的结论](cvh-p8-g6h.md) | [5848edb](https://github.com/zihaomu/cvh/commit/5848edbf04bc9c5c0660d7104a834c8daea1e6ea) |
| [P8 G6 双平台验收与发布判定](cvh-p8-g6.md) | [G6 history](https://github.com/zihaomu/cvh/commits/codex/p8-correctness-release/doc/cvh-p8-g6.md) |

### P8 December 18

| Step | Commit |
| --- | --- |
| [G7 U8 矩阵除法](cvh-p8-g7.md) | [ccce877](https://github.com/zihaomu/cvh/commit/ccce87773567726be781c7a36617b40ed45ba146) |
| [G8 x86 YUV 解码](cvh-p8-g8.md) | [a4a49e4](https://github.com/zihaomu/cvh/commit/a4a49e44bf902781efd5e2ded03cfd5386d86d5b) |
| [G9 透视变换坐标与三通道采样](cvh-p8-g9.md) | [b867fb2](https://github.com/zihaomu/cvh/commit/b867fb2555d8fd21fbc65bf35fbc4bc650dc698d) |
| [G10 F32 非零扫描](cvh-p8-g10.md) | [cec3ff9](https://github.com/zihaomu/cvh/commit/cec3ff9480f3dbeae523b2ecae97d65177197412) |
| [G16 x86 融合预处理](cvh-p8-g16.md) | [8597482](https://github.com/zihaomu/cvh/commit/85974829cc3aa72cb9b905f66ce81e3e562d8b67) |
| [G17a 同机对照](cvh-p8-g17a.md) | [8b100a2](https://github.com/zihaomu/cvh/commit/8b100a290d6f50a32e35d359cf3a8464d433e813) |
| [G17 双平台复核与剩余问题](cvh-p8-g17.md) | [G17 history](https://github.com/zihaomu/cvh/commits/codex/p8-correctness-release/doc/cvh-p8-g17.md) |

### P8 geometry and video
- [G18 真透视三通道采样](cvh-p8-g18.md)
- [G19 双行 YUV420 解码与双平面接口](cvh-p8-g19.md)
- [G20 融合预处理的常量补边](cvh-p8-g20.md)
- [G21a 六个重复超限用例的同程序对照](cvh-p8-g21a.md)
- [G21 金字塔上采样索引与内部回退复核](cvh-p8-g21.md)
- [G22a Linux 滤波重复超限专项](cvh-p8-g22a.md)
- [G22 双平台实测、剩余回退和后续顺序](cvh-p8-g22.md)

### P8 filters and input

- [G23 高斯核尺寸与滤波历史对照](cvh-p8-g23.md)
- [G24 按通道处理线性缩小与相邻像素载入](cvh-p8-g24.md)
- [G25 Canny 方向比较与弱边跟踪](cvh-p8-g25.md)
- [G26 U8 模板匹配的四列相关计算](cvh-p8-g26.md)
- [G27 透视变换的四列投影与三通道采样](cvh-p8-g27.md)
- [G28 YUY2 与 UYVY 的 x86 解码](cvh-p8-g28.md)
- [G23b 5×5 U8 高斯的 AVX2 行处理](cvh-p8-g23b.md)
- [G23c 平方盒式滤波的三行缓存](cvh-p8-g23c.md)
- [G29a 高斯 ROI 分派断言复核](cvh-p8-g29a.md)
- [G29b AVX2 双行 4:2:0 颜色转换](cvh-p8-g29b.md)
- [G29 双平台复核和剩余性能问题](cvh-p8-g29.md)

### P8 pixel operations and stability

- [G30 内置色表查表转换](cvh-p8-g30.md)
- [G31 浮点 remap 分块坐标换算](cvh-p8-g31.md)
- [G32 单通道双边滤波的距离权重表](cvh-p8-g32.md)
- [G33 M5 单精度矩阵乘法的打包和计算](cvh-p8-g33.md)
- [G34 PF6 最近邻采样与分平面补边](cvh-p8-g34.md)
- [G35 双平台验收与剩余瓶颈](cvh-p8-g35.md)

### P8 filtering, transpose, matrix multiplication and timing stability

- [G36 固定高斯滤波 AVX2 中间行的对齐](cvh-p8-g36.md)
- [G37 AVX2 三通道转置与连续写入](cvh-p8-g37.md)
- [G38 M5 上用 SME 计算单精度矩阵乘法](cvh-p8-g38.md)
- [G39 分离 Pipeline 的线程时间与实际耗时](cvh-p8-g39.md)
- [G40 双平台验收与计时诊断](cvh-p8-g40.md)
- [G41 Linux 512 方阵预打包复测](cvh-p8-g41.md)
- [G42 NEON 三通道转置](cvh-p8-g42.md)
- [G43 Linux 正态随机数的整数转换](cvh-p8-g43.md)
- [G44 AVX2 一阶 Sobel 导数](cvh-p8-g44.md)
- [G45 M5 三通道透视插值](cvh-p8-g45.md)
- [G46 Pipeline 进程周期与指令计数](cvh-p8-g46.md)
- [G47a 同步头文件测试清单](cvh-p8-g47a.md)
- [G47 双平台复核及剩余风险](cvh-p8-g47.md)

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
