# cvh Pipeline Fast Normalize v2 Reciprocal 实验计划

状态：R0–R3 完成实验候选验证；R4a 已完成（未通过）；R4b 未启动；R5 已完成
（Fast v2 未保留，Exact v1 继续作为唯一产品 Normalize 语义）。

更新时间：2026-08-21

基线：当前未提交的 Pipeline Linear L0–L7 完成工作区；正式实现和证据必须继续绑定
完整 source-state，不能复用 2026-08-20 Exact v1 的 checksum 或性能报告关闭本计划。

上位合同：

- [pipeline-module-design.md](pipeline-module-design.md) 冻结 ordered Pipeline、Exact
  normalize、Recipe 和 header-only 产品边界；
- [pipeline-p1-implementation-plan.md](pipeline-p1-implementation-plan.md) 冻结
  Recipe v1 的数值、quantize 和几何合同；
- [pipeline-performance-proof-plan.md](pipeline-performance-proof-plan.md) 冻结公平 A/B、
  OpenCV 比较和公开性能话术门槛；
- [pipeline-linear-kernel-optimization-plan.md](pipeline-linear-kernel-optimization-plan.md)
  记录 Exact v1 Linear 内核及其支持决策，本文不得改写该历史结论。

## 0. 决策与实时状态

用户批准：开展版本化的 Fast Normalize reciprocal 实验；不做全局除法替换；quantize
和所有 resize、letterbox、transform 几何除法继续保持 Exact。

| 批次 | 范围 | 状态 | 完成条件/当前证据 |
| --- | --- | --- | --- |
| R0 | 冻结 API、数值、异常、观测和 A/B 合同 | 已完成（实验候选） | 候选公开 `NormalizeMode::{ExactDivide, FastReciprocal}`；Exact v1 默认；Fast F32-only v2；首版只允许 `centered * prepared_inv_stddev` |
| R1 | prepare-time reciprocal、Recipe v2、fingerprint 和观测 | 已完成（实验候选） | 2026-08-21：候选 mode/overload、planned-stage inverse、Fast F32-only v2、v1 golden fingerprint、Info 计数、explain、kernel 后缀和 Fast→Quantize 准备期拒绝已落地；Release 与 optimization-OFF 定向构建/测试各 2/2 通过 |
| R2 | scalar 与 ARM NEON Fast executor | 已完成（实验候选） | policy 在循环外实例化；scalar/nearest/exact2/exact3、NCHW/NHWC、tail/padding/YUV 共用 prepared inverse；最终 arm64 Release 汇编确认全部 Fast 热路径 `FDIV=0`、存在 `FMUL`、无 `FRECPE/FRECPS`、无新增 call/spill，Exact 仍保留 `FDIV` |
| R3 | 正确性与产品门禁 | 已完成（实验候选） | 候选源码下 ARM Release/optimization-OFF/sanitizer/`-ffp-contract=off` 完整 Pipeline 均 67/67；Fast 14/14、零分配/header/ODR/install consumer 通过；x86_64 四目标编译链接且无 OpenCV 依赖（宿主无 Rosetta，运行不适用） |
| R4a | 同一 binary PF1–PF6 Exact/Fast A/B | 已完成（未通过） | 三次 v4 stable-profile session 已执行，metadata/numeric identity 通过；formal reporter 因 5 个 case/cache 的 CV 超过 3% 拒绝且未生成 formal artifact；[diagnostic report](../benchmark/results/internal/pipeline/stable/2026-08-21-apple-m5-normalize-fast-v2-ab-v4-diagnostic-report.md) 仅 PF5-hot 通过 benefit gate，整体保留门槛失败 |
| R4b | 扩展 F32 YUV/standalone A/B | 未开始（不启动） | R4a 前置门槛未通过；PQ/PY quantized 继续只保留 Exact 合同 |
| R5 | 证据联结与保留/回退 | 已完成（已回退） | Fast 公开 API、Recipe v2、prepared reciprocal IR/executor、专用测试和活动 benchmark runner 已移除；dated 失败证据保留；回退后 Release/optimization-OFF/sanitizer/`-ffp-contract=off` 均 53/53，header/ODR/zero-allocation/install consumer 与 x86_64 compile/link 通过 |

R0–R3 描述的是本次被测候选的历史状态，不代表当前 supported API。Fast v2 没有进入
产品；Exact v1 继续作为唯一产品 Normalize 语义，quantize 和所有几何除法从未改变。

## 1. 实验边界

本实验只改变显式选择 Fast v2 的 Normalize 数值实现：

~~~text
centered = round_f32(x - mean[c])
inv      = prepare_round_f32(1.0f / stddev[c])
output   = round_f32(centered * inv)
~~~

首版明确不做：

- 不把表达式重写成 `x * scale + bias`；
- 不使用 FMA 合并 subtraction/multiply；
- 不使用 `vrecpe` 或其他近似 reciprocal；
- 不修改 quantize 的 double `real_value / scale`、half-away rounding 或 saturate；
- 不修改 resize/letterbox scale、坐标表、padding、`PipelineTransform` 或整数除法；
- 不删除 Exact executor、fallback 或 differential oracle；
- 不把 Fast 结果写回 2026-08-20 Exact v1 的 dated evidence。

R0 冻结的公开拼写为：

~~~cpp
.normalize(mean, stddev)  // NormalizeMode::ExactDivide
.normalize(mean, stddev, NormalizeMode::FastReciprocal)

ModelInputRecipe recipe;
recipe.normalize_mode = NormalizeMode::FastReciprocal;
~~~

`PipelineRoute` 继续只表达 Scalar/NEON 等 ISA，不增加 Fast route。Fast kernel 使用稳定
`-norm-recip` 后缀，内部 route diagnostic 写
`normalize=reciprocal-multiply`；`PipelineInfo` 记录 Fast normalize stage 数量。

## 2. 兼容性合同

- 普通 `.normalize(mean, stddev)` 和现有 `ModelInputRecipe` 默认继续使用 Exact v1；
- Fast 必须由公开、可查询的 numeric policy 显式选择；不得依据 CPU、shape 或编译器自动
  改变同一 Recipe 的数值语义；
- Exact Recipe 保持 contract version、fingerprint、checksum 和 kernel 语义不变；
- Fast Recipe 使用新的 contract version，policy 进入 fingerprint，并通过
  `PipelineInfo`、`explain()`、benchmark CSV、candidate/actual kernel 和 route 可审核；
- derived reciprocal 只属于 prepare-time IR，不进入语义 fingerprint；
- Fast 参数必须 finite、stddev 非零且 reciprocal 为 finite normal；不满足时显式 Fast
  Recipe 在 `prepare()` 失败，不得静默运行另一种数值语义；Exact 继续按原合同处理；
- 同一平台和 build 下 Fast Scalar、forced NEON、Auto、vector tail 与 letterbox padding
  必须逐 bit 一致；与 Exact/独立公式比较继续使用已冻结的 F32 误差门槛并额外记录 ULP、
  checksum 和不同元素数；
- R0–R5 的 Fast v2 首批支持面只允许最终 F32；Fast normalize 后出现 Quantize 时
  `prepare()` 明确失败，不得静默降级。现有 U8/S8 Recipe 继续完整使用 Exact v1，避免
  normalize 的 1-ULP 差异跨过 half-away threshold 后改变最终字节；

## 3. 已知风险基线

- PF manifest 三组 mean/stddev 对 U8 `0..255` 枚举，reciprocal 与 Exact 分别有
  `45/256`、`89/256`、`80/256` 个值 bit pattern 不同，最大绝对差约
  `2.3841858e-7`；
- normalize 的 1-ULP 差异可以穿过 quantize half-away threshold，使最终 U8/S8 相差 1；
- 极小 subnormal stddev 可令 float reciprocal 溢出为 infinity，使 Exact 的零结果变为
  `0 * Inf = NaN`，因此 Fast 必须有独立参数门禁；
- PF1/PF2/PF4/PF5 的 640×640×3 NEON 路径每帧约执行 307,200 次 vector normalize
  `FDIV`，存在真实 A/B 价值；
- 当前 PF3 scalar fused 每帧只在 3×256 LUT 序言执行 768 次 divide，Fast reciprocal
  预计不能单独解决 PF3；general Fast 必须作为独立候选重新测量。

## 4. 实现原则

1. numeric policy 是语义参数，不是 dispatch hint；
2. prepare 生成每参数一个正确舍入的 float reciprocal，Plan 只读持有；
3. scalar、NEON、tail、padding、packed/YUV 和 staged normalize 复用同一语义 helper；
4. policy 分支必须在像素循环之外；
5. Fast kernel/route 名必须与 Exact 分开，不能复用旧 CSV 身份；
6. run 继续零堆分配；产品头继续不依赖 OpenCV；
7. quantized U8-derived exact LUT 可作为后续独立、结果不变的优化，但不能掩入本实验。

### 4.1 R2/R3 完成证据（2026-08-21）

最终 `build-core-mat-neon-tests/cvh_test_pipeline` 为 arm64 Release、`-O3`、
optimization ON。符号级审计得到：

| 路径 | Fast normalize 指令 | Exact normalize 指令 | 结论 |
| --- | --- | --- | --- |
| nearest vector/scalar | `FDIV 0`，`FMUL 6/31` | `FDIV 6/31` | vector、tail、letterbox pad 均替换 |
| exact2 NCHW/NHWC | normalize `FDIV 0`，新增 `FMUL 12/6` | normalize `FDIV 12/6` | 两边共同的 24 个 vector `FMUL` 仅属于 resize geometry |
| exact3 | `FDIV 0`，`FMUL 12/9` | `FDIV 12/9` | vector/tail 均替换 |
| scalar fused LUT | `FDIV 0`，vector `FMUL 24` | vector `FDIV 24` | 像素循环继续消费同一 LUT |
| standalone U8/F32 normalize | `FDIV 0` | Exact 路径保留 `FDIV` | mode 分支在循环外 |

所有 Fast/Exact 区域的 `FRECPE/FRECPS` 都为 0；Fast/Exact 保留独立模板实例，
`FSUB -> FMUL/FDIV` 次序未折成 affine FMA，栈帧和调用数逐路径相同，热循环没有新增
spill。产品验证同时通过 ARM Release、optimization-OFF、ASan/UBSan、
`-ffp-contract=off` 的完整 67/67，Fast 定向 14/14、零分配、header/ODR、独立
install consumer 及 x86_64 compile/link 门禁。

## 5. 正确性矩阵

- Exact Recipe golden fingerprint、全部现有 checksum 和 bit-exact dispatch 回归；
- PF mean/stddev 的 U8 全域 0..255 Exact/Fast 差分与冻结误差；
- 1/3 参数、正负 stddev、`stddev=1`、exact power-of-two reciprocal；
- Fast reciprocal 的 finite/normal 边界、subnormal、overflow、NaN/Inf/±0 拒绝；
- U8 与任意 F32 staged normalize，包括 signed zero、subnormal、NaN/Inf 输入传播；
- packed/YUV、resize/letterbox、NCHW/NHWC、pad、ROI/stride/unaligned、15/16/17 与
  31/32/33 tail；
- Scalar、forced NEON、Auto、optimization ON/OFF、ASan/UBSan、`-ffp-contract=off`、
  x86_64 compile/link、header/ODR/install consumer；
- Fast normalize 后接 Quantize 的普通 Pipeline 与 Recipe 都必须在 `prepare()` 失败；
  Exact quantize 的 half-threshold、NaN/Inf、zero point 和 saturation golden 保持不变。

## 6. A/B 与止损线

R4a 在同一 Release binary 中构造 Exact-v1 Auto 和 Fast-v2 Auto 两个 prepared Plan，
使用相同 PF1–PF6 输入、输出、ring，并按 repeat/session 交错 AB/BA 顺序。计时前验证
Scalar/Auto 一致性，正式计时只保留两个 Auto，避免无关实现干扰。默认 benchmark 路径、
canonical schema v3、OpenCV runner 和既有 reporter 完全不变；实验显式通过
`--experiment normalize-fast-v2-ab` 进入独立的
`mode=internal,suite=pipeline_numeric_ab,schema_version=1` 证据流。

R4b 仅在 R4a aggregate `performance_gate=pass` 后扩展到 F32 PY1/PY2 与
standalone U8/F32 normalize；任一单 case 的 diagnostic 信号最多允许继续诊断，不能改变
R5 保留门槛。
PQ1–PQ3、PY3/PY4 只作为 Exact byte-golden 与 Fast 拒绝门禁，不进入 Fast speedup 聚合。
hot 和至少 64 MiB streaming 分开报告。PF3 保持当前 scalar 产品路径，作为负对照；
不得在本实验中顺手恢复已回退的 general-v1。

内部保留门槛建议：

- PF1/PF2/PF4/PF5/PF6 上 Fast 相对 Exact 的三 session median 至少 `1.10×`；
- 上述正向样本的 paired 95% CI 下界至少 `1.05×`；
- PF3 是 scalar LUT 序言负对照，只要求两种 cache mode 都不低于 `0.98×`，不要求
  达到 `1.10×`；
- 另一 cache mode 不低于 `0.98×`，CV 不超过 `3%`；
- 汇编确认 Fast normalize 热循环无 `FDIV`，且没有引入调用、spill 或 run allocation；
- Exact 路径无超过 `2%` 的稳定回退；
- F32 不放宽既有 tolerance；quantized 差异必须单独列出，不能用 F32 tolerance 掩盖。

OpenCV 公开门槛继续使用上位计划的 `1.20×` median、`1.10×` CI 下界和完整家族规则。
Fast 语义的局部收益不能替代 Exact v1 的 OpenCV 结论，也不能外推到边缘设备。

## 7. 最终结果与后续边界

R4a 的三次 v4 session 已完成。strict formal reporter 首先在采样稳定性门禁拒绝：
PF1-hot、PF1-streaming、PF2-hot、PF5-streaming 和 PF6-streaming 的最大 CV 分别为
`10.736%`、`3.491%`、`5.086%`、`8.602%` 和 `3.070%`，因此没有 formal aggregate。
对同一输入生成的 diagnostic 聚合同时显示性能保留条件不可能通过：只有 PF5-hot 达到
`1.127× [1.122, 1.133]`；PF1/PF2/PF4/PF6 没有任何 cache mode 达到 `1.10×`，PF3
约为 `0.999×`，PF6-streaming 约为 `0.995×`。metadata 与数值差分门禁通过，但不能替代
稳定性和性能门槛。

已按既定止损线完整移除 Fast v2 产品候选，保留三份 v4 raw CSV/metadata、diagnostic
aggregate/report 以及候选汇编记录。R4b 未启动；Exact-regression retention gate 记为
`not applicable after rollback`，不是 pass。回退后的 Exact 产品树在 ARM Release、
optimization-OFF、ASan/UBSan 和 `-ffp-contract=off` 配置均通过 53/53；header、ODR、
zero-allocation 与独立 install consumer 通过，x86_64 四目标编译链接且无 OpenCV 依赖。

PF5-hot 仅记录为未来独立边缘 ARM 研究线索；若重启，必须新立专项并重新冻结多设备、
hot/streaming、模型精度和 API 价值门槛，不能沿用本轮失败结果直接进入产品。
