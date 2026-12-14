# cvh Pipeline PF1–PF4 Linear 内核优化实施计划

状态：已完成；L0–L7 全部关闭，L5 general-v1 已按止损线回退，exact-2×/3× 作为内部加速保留但不授权 OpenCV 性能优势话术。

更新时间：2026-08-20

基线提交：`8d2cb98bfbbf feat(pipeline): add performance proof harness`

上位合同：

- [pipeline-module-design.md](pipeline-module-design.md) 负责公开 API、顺序语义、
  Recipe 和 header-only 产品边界；
- [pipeline-p1-implementation-plan.md](pipeline-p1-implementation-plan.md) 负责已经进入
  Supported 的 P1 行为合同；
- [pipeline-performance-proof-plan.md](pipeline-performance-proof-plan.md) 负责 PF/PQ/PY
  case、OpenCV 公平基线、统计方法和公开性能话术门槛；
- 本文只负责 PF1–PF4 Linear 热路径的研究结论、候选架构、实施批次、止损线和实时证据。

发生冲突时以上位合同为准。本文不能放宽冻结的数值、公平性或性能门槛。

## 0. 实时状态

本文是 PF1–PF4 Linear 内核优化的状态所有者。批次开始、完成、回退或阻塞时，必须先
更新本表和对应证据。局部 microbenchmark 变快、代码能够编译或 candidate route 显示
NEON，都不能单独作为完成依据。

| 批次 | 范围 | 状态 | 完成条件/当前证据 |
| --- | --- | --- | --- |
| L0 | 基线归因、实际 OpenCV 路径和候选算法调研 | 已完成 | 2026-08-20：确认当前坐标表已在 `prepare()` 生成；PF1–PF4 热路径仍为 scalar 四点浮点插值；Apple M5 OpenCV 命中 KleidiCV NEON；关闭 KleidiCV 的归因对照显著缩小差距；确定优先研究 prepared block + 连续 load/table lookup 内核 |
| L1 | 冻结 Linear 专项 benchmark、route 观测和正确性 oracle | 已完成 | 2026-08-20：新增可重复 `--case ID`、schema v3 的 build/ring/prepared table/candidate+actual kernel/route/ISA/fallback 观测；PF1–PF4 filter CTest、v2/v3 reporter 兼容通过；reporter 拒绝混合 schema、缺少 PF1–PF6 或缺少 hot/streaming 的家族输入 |
| L2 | 在 `prepare()` 编译不可变 Linear block descriptor | 已完成 | 2026-08-20：exact-3×/2×/general descriptor 、逐 lane oracle、right-bound load 安全、scalar tail、plan 并发和 prepared 零分配通过；Linear route 仍为 scalar |
| L3 | PF2 水平 3×、`wx=0` 的首个 ARM NEON 原型 | 已完成 | 2026-08-20：flat-C3 TBL3 + FMA + exact U8/normalize + NCHW 直写通过；PF2 stable-method 单 session hot/streaming 相对 scalar 约 2.93×/2.98×，达到 2.0× 继续门槛 |
| L4 | PF1/PF4 水平 2×、`wx=0.5` 的共享内核 | 已完成 | 2026-08-20：`LD3+UADDLP` NCHW/NHWC kernel、负权重饱和和跨配置正确性通过；最终 hot/streaming PF1/PF2/PF4 几何平均均约 2.66×，汇编无 tile spill，达到 2.5× 扩面门槛 |
| L5 | PF3 周期表和通用 C3 Linear block 内核 | 已完成（回退） | 2026-08-20：general-v1 正确性与边界门禁通过，但三 session PF3 仅为 scalar 的 1.45–1.52×、OpenCV 的 0.45–0.48×；汇编无可补足 2.6× 差距的等价结构方案，已移除 general 产品 dispatch，保留 L2 descriptor |
| L6 | 全量正确性、fallback、跨平台和 header-only 回归 | 已完成 | 2026-08-20：Release、optimization OFF、ASan/UBSan 和 `-ffp-contract=off` 的 Pipeline 51/51；header-only/install 15/15；x86_64 compile/link、零分配、并发、forced dispatch、tail/stride/unaligned 和文档门禁通过 |
| L7 | Apple M5 stable 复测和支持决策 | 已完成 | 2026-08-20：formal 三 session 显示 exact PF1/PF2/PF4 相对 scalar 的 hot 几何提升为 2.74×/2.91×/2.39×，但对 OpenCV 仅 0.807×/0.908×/0.883×；PF1–PF6 家族 hot/streaming 为 0.903×/0.896×，不发布 Linear、家族或边缘设备优势话术 |

当前结论：Pipeline 的一次遍历融合结构和 exact-ratio 内部加速均已成立，但 PF1–PF4
Linear 仍未追平 OpenCV。保留 exact-2×/3× 是因为它们相对既有 scalar 稳定提升且通过
全部产品门禁，不等于获得公开性能 claim；general/PF3 已回退。不得使用“Linear 快于
OpenCV”“PF1–PF6 家族更快”或“边缘设备更快”的话术。

### 0.1 实时执行记录

2026-08-20，L1 启动：

- 分支和基线：`main@8d2cb98bfbbf`；开始时仅有本文及 `doc/README.md` 的计划文档改动；
- Release compare：复用 `build-core-mat-neon-compare`，配置为 Apple arm64、Release、
  `CVH_ENABLE_OPTIMIZATION=ON`、`CVH_BUILD_BENCHMARKS=ON`、
  `CVH_ENABLE_OPENCV_COMPARE=ON`；
- 后续门禁缓存：`build-b7-optimization-off`、`build-phase2-sanitize`、
  `build-v01-neon-hot-x86-cross` 的身份分别与 optimization OFF、ASan/UBSan 和 x86_64
  cross compile 匹配；开始 L6 前仍须重新核对 cache；
- L1 只修改 benchmark/observability 和本文，不改变 Linear 产品执行路径。

2026-08-20，L1 完成：

- `cvh_benchmark_pipeline_compare` 支持重复 `--case ID`；未知、重复和被 profile 排除的
  ID 明确失败；新增 CTest 同时覆盖 PF1–PF4，原 quick PF1/PF4/PF5 回归保持；
- Pipeline compare schema v3 记录 `build_config`、`ring_mib`、
  `candidate_kernel`、`actual_kernel` 和 `prepared_table_bytes`；PF1/PF2/PF4 的现有几何表
  为 15,360 bytes，PF3 为 5,376 bytes；OpenCV 不可观测字段写 `not_reported`；
- `PipelineInfo::prepared_table_bytes` 的合同冻结为 prepare-time table 逻辑 payload，不是
  Plan 总分配或 DRAM 流量；公开字段追加在结构末尾，避免改变既有位置初始化成员映射；
- reporter 使用 CSV 的真实 warmup/iters/repeats/build/ring 设置，不再为诊断输入打印固定
  stable 参数；历史 schema v2 三 session 和新 schema v3 三 session aggregate 均通过；
- reporter 按预期拒绝 v2/v3 混合输入、PF1–PF4 筛选子集和单 cache mode，避免误关
  PF1–PF6 家族门槛；
- Release targeted build、PF1–PF4 hot smoke、Pipeline unit、compare quick/filter CTest、
  Pipeline header compile 和 ODR smoke 通过；L1 没有改变 fused scalar 输出或执行路径。

2026-08-20，L2 启动：

- descriptor 挂在 geometry stage，由不可变 Plan 持有；不保存 input/output 指针或 row
  stride；
- exact-2×/3× 用整数尺寸关系判定，但每个 lane 继续以既有 `x0/x1/wx` 为 oracle；
- L2 只编译 descriptor 和 kernel kind，Linear `candidate_route` 继续为 Scalar，防止误入
  当前只支持 Nearest 的 NEON executor。

2026-08-20，L2 完成：

- geometry stage 现在持有 row-relative `PipelineLinearGeometryPlan`；descriptor 只记录
  output element、source byte base、TBL index、x weight 和连续 load 数，不缓存
  buffer 地址、row stride 或 workspace 可变状态；
- exact-3×/2× 先用 64-bit 整数尺寸关系分类，再对冻结 `x0/x1/wx` 表逐
  lane 生成 descriptor；general 允许最多 4 个 16-byte 连续 load，exact-2×/3×
  最多 3 个；只编译完整 16-pixel tile，余数保留 scalar tail；
- 独立 descriptor 测试覆盖 1920→640 exact-3×、1280→640 exact-2×、640→224
  general、1919/1281 反特化、短宽和 odd tail，并逐 lane 反解验证 source
  sample 和 load 不越行；optimization ON/OFF 专项均为 5/5，Pipeline 模块为
  40/40；
- exact-3× prepared plan 的并发执行、zero-allocation smoke、header compile/ODR、
  compare quick/filter CTest 全部通过；Recipe golden fingerprint 保持
  `10752893683202642629`，实现类型和表字节未进入语义 hash；
- PF1/PF2/PF4 的 `prepared_table_bytes` 从 15,360 增至 29,760 bytes，PF3 从
  5,376 增至 10,416 bytes；Release hot 诊断的 scalar/Auto 结果均严格一致，
  `candidate_kernel=actual_kernel=packed-f32-scalar`，未提前声称 NEON 执行；
- L1 reporter 的历史 schema v2 与最终 schema v3 三 session aggregate 再次通过；
  v3 aggregate 同步保留 candidate/actual kernel，不能只根据平台推测执行路径。

2026-08-20，L3 启动：

- 首个 candidate 限定为 packed U8 C3、Linear exact-3×、F32/NCHW 和至少一个
  16-pixel 完整 tile；其他形状、layout 和平台继续 scalar fallback；
- 原型使用 flat-C3 TBL3 连续 load/select、`vfmaq_f32` 垂直插值、v1 U8
  舍入/饱和、exact normalize 和 NCHW 直写；不使用 reciprocal 近似或改写运算
  顺序；
- 首个性能决策点只看 PF2 同一二进制中 candidate 相对 fused scalar 的 p50；
  未达 2.0× 时按 9.2 记录并移除产品 candidate，不直接扩到 L4/L5。

2026-08-20，L3 完成：

- 新增 `packed-f32-linear-x3-nchw-neon-tbl3` 内部 kernel kind；只有 packed U8 C3、
  Linear Resize、水平 exact-3×、F32/NCHW 和至少一个完整 16-pixel tile
  才会报告 NEON candidate，宽度 15、邻近 3×±1、NHWC 和非 ARM/
  optimization OFF 均稳定回退 scalar；
- 每个 16-pixel tile 把 48 个交织 output element 拆为 3 个 16-byte block；
  top/bottom 分别通过 3×16-byte 连续 load 和 TBL3 选样，用 `vfmaq_f32`
  做垂直插值，用 `fcvtas` 和 signed saturating narrow 恢复 v1 U8 边界，
  然后解交织、exact `fsub/fdiv` normalize 并直写 NCHW；
- candidate predicate 在 prepare 阶段一次性验证 tile 数、顺序、`base+48`、
  `index<48`、valid lane 和 load count；run 不每帧遍历全部 descriptor 做重复
  验证，Plan 仍为不可变。汇编审计确认热 tile 为 `tbl/fmla/fcvtas/`
  `fsub/fdiv`，tile 内没有 vector spill；
- bit-exact 测试覆盖 forced Scalar/NEON/Auto、BGR→RGB 3 参数、无 color swap
  1 参数、15/16/17 宽度、vector+scalar tail、padded/ROI/非 16-byte 对齐
  input、NHWC 回退和 48×2→16×5 的 FMA 临界舍入；
- ARM Release 和 optimization OFF 的 Pipeline 44/44 通过；ASan/UBSan 专项通过；
  x86_64 cross 的 Pipeline test/header/ODR 编译链接通过；exact-3× prepared run
  继续为 0 allocation、0 workspace、0 full-frame intermediate，并发计划测试通过；
- Apple M5 Release 的 stable-method 单 session 诊断为：hot scalar `0.880 ms`、
  NEON `0.300 ms`（`2.93×`）、OpenCV `0.274 ms`；streaming scalar `0.903 ms`、
  NEON `0.303 ms`（`2.98×`）、OpenCV `0.279 ms`。L3 达到 9.2 的继续
  门槛，但仍只是 OpenCV 的 `0.913×/0.921×`，不得宣称 PF2 已追平。
- 可移植性待办：Apple Release 的 scalar 表达式会收缩为 FMA，与 NEON
  `vfmaq_f32` 一致；Debug、禁用 contraction 或其他编译器可能拆分乘加。L6
  前必须决定并冻结共享 FMA helper/语义，删除测试中对 Debug 的例外；
  在此之前不发布跨工具链 bit-exact 话术。

2026-08-20，L4 启动：

- 新 candidate 限定为 Linear exact-2×；prepare 阶段用 descriptor/既有坐标表验证
  每个 lane 的 `x0/x1/wx=0.5`，run 阶段只对已证明的完整 tile 使用隐式相邻样本对；
- sample/interpolate/U8 主体共享，NCHW 和 NHWC 必须分别测量，不允许
  PF1 的收益遮蔽 PF4 store 回退；
- L4 完成后只在 PF1/PF2/PF4 相对旧 fused scalar 的 hot 几何平均提升
  ≥2.5×且无 case 回退超过 5% 时进入 L5。

2026-08-20，L4 进行中：

- 新增 exact-2× NCHW/NHWC 两个内部 kernel kind；第二版实际名称为
  `packed-f32-linear-x2-nchw-neon-ld3-uaddlp` 与
  `packed-f32-linear-x2-nhwc-neon-ld3-uaddlp`，共同使用 C3 `LD3`、
  exact U8 resize 和 normalize 主体，分别走 NCHW plane store 与 NHWC interleaved
  store；非 exact-2×、短于 16 pixel、optimization OFF 和非 ARM 继续 scalar；
- 第一版 `LD3 + UZP + 四路 U8→F32 + 水平 FMA` 在同机 hot 诊断中，PF1/PF2/PF4
  相对 fused scalar 分别约 `2.04×/2.98×/1.83×`，几何平均约 `2.23×`，未达到
  9.3 的 `2.5×` 门槛；汇编显示 exact-2× 已受转换和 normalize 计算吞吐约束；
- 第二版利用 `wx=0.5` 且 U8 相邻样本和不超过 510 的精确性质，改为
  `vpaddlq_u8` pairwise widen-add 后乘 `0.5`，再保持原有垂直 FMA、最终 U8
  舍入/饱和和 exact normalize；该变换不做水平提前舍入，数值陷阱测试继续 bit-exact；
- Apple M5 Release stable 参数、单 session 复核：hot 的 PF1 scalar/candidate
  `0.880/0.321 ms`（`2.74×`），PF2 `0.888/0.306 ms`（`2.90×`），PF4
  `0.879/0.369 ms`（`2.38×`），几何平均约 `2.66×`；streaming 分别为
  `0.884/0.324 ms`（`2.73×`）、`0.892/0.305 ms`（`2.92×`）、
  `0.882/0.372 ms`（`2.37×`），几何平均约 `2.66×`。全部 observed ISA 为 NEON，
  没有 case 回退超过 5%，已越过 L5 扩面门槛；candidate 对 OpenCV 仍只有
  PF1 `0.81×`、PF2 `0.91–0.92×`、PF4 `0.88×`，不得宣称已经追平；
- ARM Release Pipeline 49/49、optimization OFF 49/49、ASan/UBSan L4 专项 5/5
  通过，x86_64 cross 编译链接通过；测试覆盖 forced Scalar/NEON/Auto、两种 layout、
  两套 color/normalize 合同、padded ROI/非对齐 input、15/16/17/31/32/33 宽度、
  exact-2×±1 反特化和水平提前舍入陷阱。

2026-08-20，L4 完成、L5 启动：

- 最终 candidate/actual kernel 名冻结为 `...-ld3-uaddlp`，详细 route 为
  `map=exact2;load=ld3;horizontal=uaddlp-f32-half;tail=scalar`，避免第一版 UZP
  与第二版 pairwise candidate 在证据中同名；最终双 cache 复核全部观测到 NEON；
- Apple Clang 21 Release 汇编中每个 16-pixel tile 为 4×`LD3`、12×`UADDLP`、
  12×垂直 `FMLA`、12×`FCVTAS` 和 12×exact `FDIV`；channel/quarter 全展开，
  tile 内无函数调用、栈引用或 vector spill，source/target 各恰好 192 bytes；
- 新增 32×2→16×5 的负 `wy`、0/255 饱和边界，Scalar/NEON/Auto bit-exact；
  ARM exact-2× 专项 6/6、optimization OFF 与 ASan/UBSan 新边界用例通过；
- L5 只为内部 `C3General` descriptor 建立通用执行器，不把 640→224 shape 写进
  Recipe 或公开 API；完整 block 按 descriptor 的实际 load count 选择连续 table，逐 lane
  使用 left/right index 与 `wx`，余数保持 scalar，首轮只开放已冻结的 F32/NCHW 合同。

2026-08-20，L5 首轮原型与止损复核：

- `general-v1` 使用每 16 output pixel 三个 flat-C3 descriptor block；PF3 的 42 个
  block 中 30 个精确加载 3×16 bytes、12 个加载 4×16 bytes，top/bottom table 各只
  加载一次，再分别 TBL left/right，保持 top/bottom 水平 FMA、垂直 FMA、U8 边界、
  exact normalize 和 NCHW direct store；未加入任何 640→224 shape 分支；
- Apple M5 Release、stable 参数的三次独立 PF3 probe 可重复：hot candidate
  `0.074–0.075 ms`、streaming `0.076 ms`，相对 fused scalar 约 `1.44–1.52×`；
  observed ISA 均为 NEON，hot CV 在后两次为 `0.9–1.1%`；
- 同批 OpenCV 为 hot `0.034 ms`、streaming `0.036 ms`，candidate 仅为 OpenCV 的
  `0.45–0.48×`，而冻结的 1.20× 目标要求约 `≤0.029 ms`。差距约 2.6×，不能用
  采样波动或微调解释；进入汇编止损审计，在证明存在结构性 >2× 方案前不扩 NHWC、
  不新增 shape 特化，也不把 general candidate 视为产品支持。

2026-08-20，L5 完成并回退、L6 启动：

- general-v1 在 ARM Release 通过 Pipeline 54/54，ARM Release、optimization OFF、
  ASan/UBSan 的 L5 专项均为 6/6，x86_64 cross 编译链接通过；这证明回退原因是性能
  门槛，而不是用未完成的正确性掩盖慢结果；
- Release 汇编的 PF3 加权热路径约 469 instructions/16-pixel tile；每 descriptor 的
  固定插值主体约 111 instructions，post-tile 仍有 12×exact `FDIV`。虽然存在 48-byte
  flat-block stack round trip，但移除 spill、switch 和全部可避免 table overhead 仍不可能
  补足约 2.6× 差距；20/7 的整数步进虽周期重复，但冻结 float32 planner 在六个 phase
  产生 3–7 种不同 `wx` bit pattern，不能用七权重表等价替代；reciprocal、重排 FMA
  或 PF3 shape 特化不满足冻结合同；
- 已移除 general kernel kind、predicate、executor、dispatch 和 general-only runtime
  测试；`C3General` 恢复 scalar product route。L2 general descriptor 和逐 lane/bounds
  测试保留，exact-2×/3× 产品路径未改变；回退后 ARM Release Pipeline 50/50 通过；
- 三个 PF3-only stable 参数 CSV、metadata 与完整失败判断保存在
  [2026-08-20 general-v1 rollback report](../benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-general-v1-rollback.md)；
  filtered evidence 不进入 PF1–PF6 family reporter，冻结门槛和 tolerance 均未修改；
- L6 从回退后的最终产品集合开始，先冻结跨工具链 FMA 语义，再完整重跑 optimization
  ON/OFF、sanitizer、forced dispatch、header/ODR/install、zero-allocation/concurrency 和
  x86_64 compile gate。

2026-08-20，L6 进行中：

- 新增内部 `linearInterpolateU8DerivedF32()`：AArch64 显式执行
  `std::fma(second-first, weight, first)`，optimization OFF 也保持相同语义；非 AArch64
  保留既有表达式，避免 generic x86_64 为每个 lerp 引入 `_fmaf` 调用和 scalar 回退；
- helper 只覆盖 U8-derived Pipeline resize：packed/quantized/YUV scalar fusion、U8
  staged resize/letterbox，以及 exact-2×/3× 的 scalar tail；任意 F32 stage、planner
  坐标表达式和 YUV color matrix 不在本次冻结范围，不能扩大为全架构 bit-exact 话术；
- exact-3× FMA 临界测试已移除 `NDEBUG` 例外，ARM Debug+ASan/UBSan 下 scalar 与
  NEON 首次无条件 bit-exact；新增可复用 `build-pipeline-fma-contract-off`（Release、
  optimization ON、`-ffp-contract=off`）后同一专项通过；
- contract-off ARM64 二进制没有未解析 `_fma/_fmaf` 符号，scalar 路径实际生成
  `FMADD`，证明结果来自显式 helper 而不是 compiler contraction；exact-3× 扩为
  51→17、exact-2× 扩为 34→17，覆盖 16-pixel vector 与 scalar tail，exact-2× 同时
  覆盖 NCHW/NHWC，Scalar/NEON/Auto 三种 dispatch 全输出 bit-exact。

2026-08-20，L6 完成、L7 启动：

- ARM Release、optimization OFF、Debug ASan/UBSan 和 Release
  `-ffp-contract=off` 的 Pipeline 均为 51/51；相关 Pipeline header/ODR/smoke/
  zero-allocation CTest 分别为 7/7、5/5、5/5 和 5/5，sanitizer 无诊断；
- 独立 `check_header_only_contract.sh` 完成 public-header、依赖、macro、临时安装与
  consumer 验证，15/15；产品仍为 header-only，Pipeline 产物无 OpenCV 链接依赖；
- x86_64 Release cross compile/link 覆盖 Pipeline unit、smoke、zero-allocation、header
  compile 和 ODR；所有 Pipeline 产物均为 x86_64，且没有未解析 `fma/fmaf` 符号，
  证明非 AArch64 继续使用既有表达式而未引入逐 lerp runtime call；宿主无 Rosetta，
  因此该配置只作为 compile/link gate；
- padded stride、ROI/non-contiguous、unaligned input、15/16/17/31/32/33 width、
  vector tail、exact-ratio 反特化、forced fallback 和 immutable prepared-plan 并发均由
  全量测试覆盖；Recipe golden fingerprint 保持 `10752893683202642629`；
- `check_docs.sh`、`git diff --check` 和 general 产品符号清理检查通过。L6 不冻结
  planner 坐标表达式、任意 F32 或完整 YUV color-matrix 的跨工具链 bit-exact 合同；
  L7 现在按完整 PF1–PF6 manifest 采集新证据，不使用 L5 的 filtered CSV 关闭家族门槛。

2026-08-20，L7 完成：

- 第一组 `linear-exact-kernels-session-*` 数字与后续结果一致，但 metadata 中 cvh dirty、
  OpenCV revision/source/build、CPU、CMake 和完整命令为 `unknown`；该组 CSV/aggregate/
  report 原样保留为诊断，不进入正式支持判断；
- benchmark metadata 现显式记录 cvh/OpenCV commit 与 dirty 状态、dirty source-state
  fingerprint、CPU、OpenCV source/build、CMake options 和完整命令；正式 reporter 默认
  拒绝缺失/`unknown`、metadata/CSV 参数不一致或 session 间 source/build identity 混合。
  `--allow-incomplete-metadata` 只允许历史诊断，不能关闭门槛；
- formal reporter 还逐 case 冻结 input/output、format/layout、geometry/interpolation，
  并逐 `(case, cache, implementation)` 校验三次 session 的 checksum、algorithm path、
  candidate/actual kernel、route/ISA、fallback、结构与内存字段一致；聚合不再静默采用
  首次 session 的路径。权威 v3 正例与既有 v5 aggregate 完全一致；篡改单次
  `actual_route` 的负例在写出 CSV/Markdown/metadata 前失败，历史 diagnostic 模式仍可用；
- 第二组 `linear-exact-kernels-v2-session-*` 补齐了基本 source/command 声明，但尚未绑定
  OpenCV source/build、manifest 和实际 compare binary 指纹；相关 aggregate/report 也
  原样保留为过渡诊断，不作为最终入口；
- 权威 raw evidence 为 `linear-exact-kernels-v3-session-{1,2,3}`：Apple M5、Release、
  单线程、warmup 20、50 frames/sample、15 samples、hot + 64 MiB streaming；三次使用
  cvh `8d2cb98` dirty source state
  `sha256:b5ee401fcf959ade8834b5e93c874ea7ed6c87347699e55b93089e5f922a26b5`，
  OpenCV `d48bf69`（仅 `.gitignore` dirty）、source state `sha256:323c…22ad`、
  `core/imgproc` build state `sha256:14ab…b35a`，并绑定 manifest 与 compare binary；
- [formal final report](../benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-v5-report.md)
  显示 PF1 exact-2× NCHW 对 OpenCV hot/streaming 为 `0.807×/0.808×`，PF2
  exact-3× NCHW 为 `0.908×/0.919×`，PF4 exact-2× NHWC 为 `0.883×/0.884×`；
  三者相对旧 fused scalar 分别约 `2.74×/2.73×`、`2.91×/2.93×`、
  `2.39×/2.37×`，三 case scalar 加速几何平均约 `2.67×/2.67×`；
- PF3 在 general-v1 回退后保持 scalar，对 OpenCV 为 hot `0.313×`、streaming
  `0.319×`；PF1–PF6 家族对 OpenCV hot/streaming 几何平均为 `0.903×/0.896×`，
  fused 相对 staged 为 `4.122×/4.052×`。结构/L2 内部融合成立，Linear predicate 与
  家族最终门槛失败；按计划不启动 ARM Linux L4 话术复测；
- exact-2×/3× 满足数值、fallback、边界、零分配、跨配置和相对 scalar 收益门槛，
  因此作为不可见的内部优化保留；它们没有任何 `1.20× OpenCV` predicate。PF5
  Nearest hot 是本轮完整报告中仅有的设备绑定通过项；streaming 因 2/3 session
  stability 失败，不属于通过项。PF5 不属于 Linear 成果，也不授权家族或边缘设备结论；
- 证据的权威/诊断关系由
  [Linear exact-kernel evidence index](../benchmark/results/opencv/pipeline/stable/2026-08-20-apple-m5-linear-exact-kernels-evidence-index.md)
  固定；L0–L7 到此关闭，后续若继续追 OpenCV，应建立新的语义/算法计划，而不是在本
  计划继续堆叠 general micro-optimization。

## 1. 为什么单独建立本计划

PF1–PF4 的问题与早期 Pipeline 架构问题不同：

- 最终稳定报告已经证明 fused path 为 1 execution group、0 完整中间图、0 workspace、
  0 planned allocation/run；
- PF1–PF6 fused 相对 cvh staged 的 hot 几何平均收益为 `2.508x`，说明 Pipeline 融合本身
  有效；
- PF1–PF4 对 OpenCV 的 hot speedup 只有 `0.296x`、`0.311x`、`0.311x`、`0.372x`；
- 失败的 `linear-gather-normalize-neon-v1` 已证明：保持逐 lane gather 的访问方式，仅把
  normalize 和部分算术改成 NEON，不足以获得收益。

因此本轮不是继续堆叠局部 SIMD，而是验证一种新的 Linear 数据通路。它必须在投入通用
实现前，通过具体 shape 和量化止损线证明值得继续。

## 2. 冻结基线和目标差距

Apple M5 正式基线来自
[2026-08-18 final consumed-output report](../benchmark/results/opencv/pipeline/stable/2026-08-18-apple-m5-report-lut-consumed-v2.md)。
下表中的“目标延迟”是 `OpenCV / 1.20`；它只是直观预算，正式结论仍必须同时通过稳定性
和置信区间门槛。

| Case | 输入→输出 | 布局 | cvh fused hot | OpenCV hot | 追平需加速 | 达到 1.20× 所需 cvh 延迟 | 当前内核需加速 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| PF1 | 1280×720 BGR8→640×640 RGB F32 | NCHW | 0.896 ms | 0.265 ms | 3.38× | ≤0.221 ms | 4.06× |
| PF2 | 1920×1080 BGR8→640×640 RGB F32 | NCHW | 0.927 ms | 0.284 ms | 3.27× | ≤0.237 ms | 3.92× |
| PF3 | 640×480 RGB8→224×224 RGB F32 | NCHW | 0.113 ms | 0.035 ms | 3.23× | ≤0.029 ms | 3.88× |
| PF4 | 1280×720 BGR8→640×640 RGB F32 | NHWC | 0.944 ms | 0.352 ms | 2.68× | ≤0.294 ms | 3.22× |

这些数字表明本轮需要 3.2×–4.1× 的架构级提升。5%–20% 的算术、LUT 或循环展开优化
可以作为附属收益，但不能关闭本计划。

## 3. L0 调研结论

### 3.1 cvh 当前热路径

`planner.hpp` 已在 `prepare()` 为 Linear 生成 `x0/x1/y0/y1/wx/wy`。运行时主要成本是：

1. 每个输出像素、每个通道分别读取四个离散 U8 样本；
2. 按“上行水平、下行水平、垂直”顺序执行浮点双线性插值；
3. 按 P1 v1 语义 saturate/round 回 U8；
4. 通过每通道 256-entry LUT normalize；
5. 直接写 NCHW 或 NHWC F32 tensor。

坐标计算已不在 run 热循环中。下一轮优化的主问题是 C3 交织输入的取样方式、块级数据
复用、U8 语义边界后的 normalize，以及布局直写，而不是再次缓存坐标。

### 3.2 实际 OpenCV 对手

Apple M5 采样确认 `cv::resize` 命中 KleidiCV ARM NEON HAL。PF1 OpenCV 完整链约
`0.263 ms`，采样占比约为：

- KleidiCV C3 Linear resize：58%；
- split：13%；
- 三次 U8→F32 convert/normalize：29%。

关闭 KleidiCV 的 Release/OpenCL OFF/IPP OFF 归因对照得到：

| Case | OpenCV 正式基线 | OpenCV 无 KleidiCV 诊断 | KleidiCV 对完整链的倍率 |
| --- | ---: | ---: | ---: |
| PF1 | 0.265 ms | 0.640 ms | 2.42× |
| PF2 | 0.284 ms | 0.804 ms | 2.83× |
| PF3 | 0.035 ms | 0.111 ms | 3.17× |
| PF4 | 0.352 ms | 0.713 ms | 2.02× |

无 KleidiCV 数据只用于归因，不是正式竞争基线，也不能进入公开 speedup。正式对手始终
是 `opencv_best_valid`，包括目标平台上实际启用的有效优化后端。

### 3.3 可复用的算法模式

调研得到两类成熟路径：

- separable horizontal/vertical resize，配合两个滚动行缓存；
- 在 setup/prepare 阶段生成 block/indirection/weight，再由 ISA 微内核消费连续源块。

PF1–PF4 的正式对手使用第二类中的 C3 element-vector/table lookup 路径：一次加载两到
三个连续 16-byte source vector，通过 NEON table lookup 形成待插值元素，避免逐 lane
标量 gather。cvh 已有 `prepare()` 生命周期，因此可以把常量生成移出每帧执行，并直接
融合 normalize/layout store。

滚动行缓存保留为备选研究路线，但不是第一优先级：它可能引入 workspace，PF2/PF3 的
垂直源行复用有限，而且单独 resize 后再 normalize 会重新物化中间结果。

## 4. 数值和产品合同

### 4.1 Recipe v1 语义不变

优化后的每个输出元素必须保持：

~~~text
top    = float(a) + (float(b) - float(a)) * wx
bottom = float(c) + (float(d) - float(c)) * wx
u8     = saturate_round(top + (bottom - top) * wy)
f32    = (u8 - mean[channel]) / stddev[channel]
~~~

其中运算顺序、边界映射、U8 舍入、通道含义和最终 F32 oracle 均沿用 P1 v1。禁止在同一
Recipe id 下静默改成：

- 先垂直、后水平的不同舍入顺序；
- 定点权重近似；
- 浮点 resize 后直接 normalize；
- 通过 affine/FMA 改写造成不同输出；
- 允许 1 U8 LSB 差异来换取速度。

KleidiCV 风格的定点极速语义如未来确有必要，必须单独提出 Recipe/operation 版本和迁移
方案，不属于 L1–L7。

### 4.2 Header-only 和依赖边界

- 所有产品实现继续位于公开 header 或其 `detail` header；
- `cvh::headers` 不新增 OpenCV、KleidiCV、摄像头、ROS 或推理 runtime 依赖；
- NEON intrinsics 必须有可靠 scalar fallback，并在非 ARM 平台可编译；
- 默认 configure 不查找 OpenCV；OpenCV 只存在于可选 compare target；
- 不增加运行时生成代码、动态加载或二进制 microkernel 库。

### 4.3 Prepared plan 和并发

- block descriptor 在 `prepare()` 生成，Plan 持有不可变数据；
- descriptor 不保存某一次输入/output buffer 的裸指针；
- `run()` 不修改共享 plan 状态，保持同一 prepared plan 并发执行合同；
- hot path 不做堆分配，不重新生成完整 x/y 表；
- descriptor 内存、prepare 时间和 one-shot 摊销必须单独测量，不能只报告 prepared hot
  latency；
- 不为追求“零 workspace”把大尺寸可变行缓冲放到栈上。

## 5. 目标内核架构

### 5.1 Plan-time Linear block descriptor

L2 首先建立内部、不可公开依赖的 block 描述：

~~~text
LinearGeometryPlan
  y descriptors: source row 0/1 + wy
  x block descriptors:
    source byte base
    table indices for left/right samples
    wx values or exact-ratio tag
    valid lane count / tail policy
~~~

descriptor 按输出宽度生成，而不是按整幅二维输出复制。实现必须记录其字节数，并确认
不同输入 row stride 可以在 run 时安全解析；如果某种描述依赖 stride，必须在 prepared
输入合同中明确校验，不能复用错误地址。

### 5.2 ARM NEON tile

候选 tile 的数据流固定为：

~~~text
top/bottom packed C3 continuous loads
  -> TBL2/TBL3 sample selection
  -> v1-order float Linear interpolation
  -> v1 U8 saturate/round boundary
  -> exact normalize implementation
  -> channel mapping
  -> direct NCHW/NHWC F32 store
~~~

不得物化完整 resized U8 图或 F32 HWC 中间图。小型寄存器/固定 tile 临时值允许存在，
但必须在结构报告中与 full-frame intermediate 区分。

本文所说的“一次融合遍历”只表示不通过多个完整 stage 重复扫描并物化整幅中间图，不
表示每个 source byte 在物理缓存或 DRAM 中恰好读取一次。实际内存流量只能由具备相应
计数器的目标设备证明。

normalize 可以比较 LUT lane load、向量除法或其他等价实现，但候选进入产品前必须通过
冻结 oracle；不能先假设数学等价就等同于 Recipe v1 的位级/误差合同。

### 5.3 Shape 特化和通用路径的边界

| Case | 水平关系 | 首轮利用方式 |
| --- | --- | --- |
| PF2 | 1920→640，`source_x=3x+1`，`wx=0` | 跳过水平算术；验证 3× patterned select、垂直插值和 NCHW store |
| PF1/PF4 | 1280→640，`wx=0.5` | 固定半权重；共享 resize tile，分别验证 NCHW/NHWC store |
| PF3 | 640→224，比例 20/7 | 每 7 个输出像素的整数步进周期重复；`wx` 仍逐输出保存；验证通用预编译 block 表 |

exact-ratio predicate 必须显式命名和上报。PF1/PF2 特化成功不能被描述为“任意 Linear
resize 已优化”；只有 L5 完成后才能评估通用 C3 Linear predicate。

## 6. 实施批次

### 6.1 L1：专项测量和观测

工作：

- 复用 `cvh_benchmark_pipeline_compare` 和 PF manifest，不新建一次性 benchmark target；
- 增加或复用 PF1–PF4 单 case/filter 能力，缩短候选迭代；
- CSV 区分 scalar reference、candidate/actual kernel、candidate/actual route、observed ISA
  和 fallback reason；
- 保留 OpenCV 完整链和独立 scalar oracle；
- 将 `prepared_table_bytes`、workspace、planned allocation/run 和完整中间图数量带入
  结果；该字段只统计 Plan 持有的预计算 table 逻辑 payload；
- 建立同一机器、同一 build、同一输入、同一采样参数下的 candidate A/B probe 模板。

完成条件：单 case quick correctness 和 hot probe 可重复；强制 Scalar/NEON/Auto 的实际
路径可审核；benchmark 本身不改变产品依赖。

### 6.2 L2：Prepared block IR

工作：

- 在 Pipeline 内部 IR 中加入 Linear block/table 表达，不改变 fluent API；
- 生成 exact-3×、exact-2× 和 general 三种内部标签；
- 给 descriptor 生成器建立独立 scalar 检查，验证每个 lane 的 x0/x1/wx；
- 处理首尾 clamp、输入宽度 1、odd output、非整 vector tail；
- 保持旧 scalar executor 可直接回退。

完成条件：所有现有 Pipeline 测试结果不变；prepared run 零分配和 plan 并发通过；新增
descriptor 不应使非 Linear 或不匹配 predicate 的 run latency 稳定回退超过 2%。

### 6.3 L3：PF2 首个架构原型

PF2 被选为第一原型，因为 `wx=0` 消除了水平浮点插值，可以单独验证 source block 选择、
垂直插值、U8 边界、normalize 和 NCHW store，而不会把多个未知因素混在一起。

工作：

- 实现 ARM64 C3 exact-3× block load/table-select；
- 保持 current v1 的垂直计算和舍入；
- 直接写 RGB F32/NCHW；
- 覆盖 BGR→RGB 和无 channel swap；
- 实现安全 tail，不依赖越界向量读取；
- 为 predicate 不匹配、CPU 不支持和 forced mode 记录明确 fallback。

完成条件：见 8、9 节。失败候选保留测量和根因，产品代码回退。

### 6.4 L4：PF1/PF4 exact-2×

工作：

- 实现 C3 exact-2×、固定 `wx=0.5` block kernel；
- 共享取样和插值主体；
- NCHW 采用通道分离直写，NHWC 采用交织直写；
- 比较 normalize 成本和 store 布局成本，不用 PF1 的结果推断 PF4；
- 覆盖 640 宽恰好整块和非整块相邻尺寸。

完成条件：PF1/PF4 分别通过，不允许一个布局变快掩盖另一个布局回退；通过 9.3 的扩面
门槛后才开始 L5。

### 6.5 L5：PF3 和 general block

工作：

- 将 PF3 的 20/7 周期编码为预编译 block 描述；
- 支持 predicate 范围内的任意 downscale x table，不为每个 shape 手写内核；
- 验证 block 跨 source load 边界、右边界和短 tail；
- 将 descriptor 生成成本与运行收益分开报告；
- 如果 general path 无法达到门槛，保留已证明的 exact-ratio predicate，不强行扩面。

### 6.6 L6：产品回归

至少完成：

- Pipeline targeted tests 和全部相关 CTest；
- optimization ON/OFF；
- forced Scalar、forced NEON、Auto；
- ARM64 observed-NEON 运行和 x86_64/non-ARM compile；
- ASan/UBSan；
- public-header、ODR、install consumer、header-only contract；
- padded row stride、ROI/non-contiguous、unaligned input/output、vector tail；
- 同一 prepared plan 多线程只读执行；
- `git diff --check` 和文档检查。

### 6.7 L7：正式证据

Apple M5 复测必须复用上位性能计划的 stable 方法：

- Release、单线程；
- 3 个独立 session；
- warmup 20、50 frames/sample、15 samples；
- hot 和 64 MiB streaming；
- timed output 在计时区外消费；
- 不覆盖任何已有 CSV、metadata、aggregate 或 report；
- 同时报告对 cvh staged、旧 fused scalar 和 `opencv_best_valid` 的结果。

如果 Apple M5 家族门槛仍失败，不启动 ARM Linux L4 公开话术复测。精确 predicate 通过
时只发布绑定设备、shape、布局、插值和 cache mode 的结论。

## 7. 正确性矩阵

### 7.1 主 case

- PF1、PF2、PF3、PF4 的冻结输入、颜色、mean/stddev、输出 layout；
- scalar fused、candidate、Auto、staged reference 和独立 oracle；
- 每个 case 校验 output checksum、最大误差、route 和 observed ISA。

### 7.2 边界和反特化 case

- 输出宽度位于 vector 宽度的 `-1/0/+1`；
- odd source/output width、height；
- source width/height 为 1；
- upscale、轻度 downscale、大比例 downscale；
- exact-2×/3× 邻近但不相等的比例，证明 predicate 不会误命中；
- BGR/RGB、color stage 存在/省略；
- 1 组和 3 组 mean/stddev；
- NCHW/NHWC；
- padded row、ROI、unaligned address；
- 尾部靠近最后一个合法 source pixel，验证没有越界 load。

### 7.3 Dispatch

- forced Scalar 始终使用 reference；
- forced NEON 在支持 predicate 上报告真实 NEON；
- Auto 只能在 CPU、shape、layout、dtype 和语义全部匹配时选择候选；
- 不支持平台保持可编译并稳定 fallback；
- candidate route 与 actual/observed path 分开记录，不能由编译平台推断执行 ISA。

## 8. 候选进入产品的门槛

每个候选必须同时满足：

- 数值门禁完全通过，不降低 tolerance；
- 无越界、无未定义行为、无隐藏 run-time allocation；
- scalar fallback 和 forced dispatch 完整；
- 对不匹配 predicate 没有超过 2% 的稳定回退；
- 同一 Release build、同一 case、同一采样参数的多次 probe 可重复；
- 记录 actual route 和 observed ISA；
- 代码规模、descriptor 内存和 prepare 成本与收益成比例。

只满足性能、不满足任一正确性或边界条件的候选必须回退。

## 9. 性能继续门槛和止损线

### 9.1 探索 probe

单次 probe 只用于排序候选，不用于完成批次或公开话术。probe 必须使用 Release、固定
线程和完全相同输入；结果至少同时包含旧 fused scalar 和 candidate。

### 9.2 首个 ISA 原型门槛

L3 PF2 首个可运行 NEON 原型只有在以下条件下才扩充更多布局/参数：

- 相对当前 fused scalar p50 至少 `2.0x`；
- 实际观察到 NEON；
- 正确性、tail 和 stride 已通过；
- run 仍为 0 堆分配、0 full-frame intermediate。

如果失败，记录瓶颈并回退该候选；只允许再验证一个结构明显不同的方案，例如 PF1/PF4
exact-2× 连续块或 separable tile。第二种架构仍达不到 `2.0x` 时，停止扩大 Linear ISA
实现，重新评估 Recipe v1 语义成本，而不是继续堆叠微优化。

### 9.3 通用化门槛

L4 完成后，只有 PF1/PF2/PF4 相对旧 fused scalar 的 hot 几何平均提升至少 `2.5x`，且
没有 case 回退超过 5%，才进入 L5 general/PF3。这个门槛低于最终所需的约 3.2×–4.1×，
用于判断新数据通路是否已经表现出足够斜率。

### 9.4 最终门槛

最终性能结论完全复用上位计划：

- 精确 predicate 的 3-session median speedup 至少 `1.20x` OpenCV；
- paired 95% confidence interval 下界至少 `1.10x`；
- 通过 stability 和另一 cache mode 不低于 `0.90x` 的要求；
- 家族结论还要求 PF1–PF6 几何平均至少 `1.20x`，且没有主 case 低于 `0.95x`。

无 KleidiCV OpenCV、单次最好值、只算 resize 不算 normalize/layout/store，都不能替代
上述门槛。

## 10. 明确不做

- 不修改公开 fluent API 或增加 Linear 专用用户 API；
- 不把 PF1–PF4 shape 写入公开 Recipe；
- 不引入 OpenCV/KleidiCV 产品依赖或复制其代码；
- 不在本计划中增加摄像头、V4L2、ROS、推理 runtime adapter；
- 不扩展到 NV12/NV21、letterbox、quantize 或后处理；
- 不用多线程掩盖单核内核问题；
- 不以更弱的 OpenCV 配置替换正式基线；
- 不放宽误差、删减慢 case、关闭 checksum 或省略 output consumption；
- 不在未证明 exact-ratio 架构前建设大而全的通用 resize 框架。

## 11. 失败记录要求

每个被回退候选必须记录：

- candidate 名称和提交/dirty revision；
- build 配置、机器、实际 ISA；
- 正确性状态；
- PF case、cache mode、p50/CV 和相对 scalar/OpenCV 比值；
- profile 或计数器显示的主要成本；
- 回退原因和不继续扩面的判断；
- 产品路径已移除、冻结门槛未改变。

失败报告使用新的 dated 文件，不覆盖既有报告。Git history 保存实现尝试，当前计划只保留
影响后续决策的结论。

## 12. L1 启动清单

开始实现前按顺序完成：

1. 复核当前 branch、worktree 和基线提交；
2. 列出并检查可复用 Release compare、optimization OFF、sanitizer 和 cross build cache；
3. 将 L1 状态更新为“进行中”；
4. 为 PF1–PF4 建立可筛选、可复现的 quick correctness 和 hot probe；
5. 冻结旧 fused scalar 数字及 actual route；
6. 先提交 benchmark/observability 基础设施，再开始 L2 block descriptor；
7. 每批先 targeted test，再扩到模块和仓库级门禁。

本文建立后，下一项工作是 L1，不直接跳到 NEON 实现。
