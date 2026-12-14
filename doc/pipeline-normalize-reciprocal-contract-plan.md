# cvh Pipeline Normalize Reciprocal 单一数值合同计划

状态：N0 进行中；上位合同、cross-revision harness 和最终红队加固已完成，产品代码当前
仍为 Exact Normalize；尚待用户授权并建立干净 Exact baseline commit/worktree，未开始 N1
产品修改。N0 暂不具备独立证明能力的 assembly/model-quality 外部门禁保持 fail-closed，
不会被声明性 JSON 误判为 pass。

更新时间：2026-08-22

本计划落实以下产品决策：Core/Imgproc 继续以 sibling OpenCV 为结果参考并保持 Exact
divide；Pipeline 的 `normalize(mean, stddev)` 只保留一种公开语义，在 `prepare()` 计算
逐通道 reciprocal，在 `run()` 执行 subtract-then-multiply；Quantize 自身的
`real_value / scale` 和全部 resize/letterbox/transform 几何除法继续保持 Exact；
`ModelInputRecipe` 只是同一 ordered Pipeline 的快捷构造器，不新增用户可选版本、模式或
另一套执行引擎。

这是一次有意的、破坏旧 Pipeline bit pattern 的数值合同迁移，不是对已回退 Fast v2
实验的恢复或翻盘。新合同在 N1--N5 关闭前仍不是 Supported 当前行为；旧 Exact P1
验收、dated checksum 和性能报告只作为历史 baseline，不能直接为本计划关门。

上位文档：

- [pipeline-module-design.md](pipeline-module-design.md) 当前记录 Supported Pipeline 与
  Recipe 合同，N0 必须同步其 Normalize、Recipe 和数值章节；
- [pipeline-p1-implementation-plan.md](pipeline-p1-implementation-plan.md) 保存 P1 历史
  实现事实，N0 只能追加“后续合同迁移”记录，不能改写当时的 Exact 验收结果；
- [pipeline-performance-proof-plan.md](pipeline-performance-proof-plan.md) 冻结公平 A/B、
  OpenCV 与边缘设备公开话术门槛；
- [pipeline-fast-normalize-reciprocal-experiment-plan.md](pipeline-fast-normalize-reciprocal-experiment-plan.md)
  是已完成并回退的双模式实验历史。本计划不恢复其中的公开 `NormalizeMode`、Recipe v2
  或 Exact/Fast 双产品路径。

## 0. 决策与实时状态

| 批次 | 范围 | 状态 | 完成条件/当前证据 |
| --- | --- | --- | --- |
| N0 | 冻结单一 API、数值、兼容、基线和证据合同 | 进行中（harness 已完成；待 Exact baseline commit） | 上位合同与 schema v4/cross-revision tool 已落地；bitwise oracle、raw recomputation、artifact snapshot、source lineage、AB/BA chain、registry 和输出 no-replace 门禁均通过独立复核；assembly/model-quality 在真正 verifier 就绪前 fail-closed；正式 baseline 必须在当前完整成果形成干净 commit 后冻结 |
| N1 | prepared reciprocal IR、planner 和 fingerprint | 未开始 | Plan 按值只读持有 active-channel reciprocals；无 mode/runtime branch；新语义进入 fingerprint |
| N2 | scalar/staged/fused/YUV/quantized executor | 未开始 | 所有 Pipeline Normalize 路径统一使用 subtract-then-multiply；Quantize 和几何公式不变 |
| N3 | ARM NEON、tail、padding 和 fallback | 未开始 | vector/tail/pad/scalar fallback 逐 bit 等于同一 reciprocal oracle；热 normalize 无 `FDIV` |
| N4 | Recipe 等价与完整正确性门禁 | 未开始 | `ModelInputRecipe` 与普通 Pipeline 同链逐元素一致；Core/Imgproc、几何和 Quantize 独立反例通过 |
| N5 | header-only、零分配和跨平台门禁 | 未开始 | Release/opt-off/sanitizer/`-ffp-contract=off`、header/ODR/install、x86 compile/link 全通过 |
| N6 | M5 诊断和真实边缘 ARM 性能证据 | 未开始 | 不暴露双模式 API；使用冻结 Exact baseline 与 reciprocal candidate；公开话术继续服从上位门槛 |
| N7 | 文档、迁移说明和最终支持记录 | 未开始 | 总设计、README、Recipe 表、benchmark index、dated report 与代码一致 |

N0–N7 的状态以本文件为准。每批开始、完成、回退或阻塞时先更新本表，再进入下一批。

2026-08-22，N0 正式启动：

- 已重新核对 branch、dirty worktree、顶层 `AGENTS.md`、本计划和现有 build cache；
- 当前产品实现确认仍为 Exact Normalize，历史 Linear/benchmark/evidence 修改全部原样保留；
- 当前 `HEAD=8d2cb98bfbbffd1c2962943b5b362318bc4c0974`，但 Linear L0--L7 与后续证据仍在
  dirty worktree 中，因此该 HEAD 不能代表待冻结的 Exact baseline；
- 已确认可复用的原生 ARM Release/OpenCV compare、optimization OFF、ASan/UBSan、
  `-ffp-contract=off` 和 x86_64 cross caches，后续仍须在每次构建前复核完整 identity；
- 现有 ARM Release Exact binary 的诊断运行通过 Pipeline 53/53，以及 header、ODR、
  zero-allocation smoke；该 binary 尚未绑定干净 source revision，只能证明回退后工作起点
  健康，不能充当 formal baseline；
- 三份上位合同文档已同步；正在复用既有 PF/canonical compare 基础设施设计
  benchmark-only 的 cross-revision producer/orchestrator/reporter 与 decision manifest；
- N0 的正式 Exact baseline commit 尚未建立，因此 N1 产品代码修改仍被停止条件禁止。

2026-08-22，N0 上位合同同步完成：

- `pipeline-module-design.md` 保留当前 P1 Exact Supported 事实，同时标出 reciprocal 为
  尚未 Supported 的单一合同迁移；
- `pipeline-p1-implementation-plan.md` 只追加后续迁移记录，不改写 2026-08-10 的 Exact
  checksum、fingerprint、性能或完成日期；
- `pipeline-performance-proof-plan.md` 已冻结等价 prepared-reciprocal OpenCV baseline、
  两个 revision/binary 的 AB/BA A/B、默认 7 session、p95 与两类 ARM Linux 门槛；
- 旧双模式 Fast R4a 继续记录为失败且已回退，不能为本计划关门；文档检查与
  `git diff --check` 通过。

2026-08-22，N1--N4 只读实施前审计完成（未启动产品修改）：

- 当前 `include/`、`test/` 已无 `NormalizeMode`、Fast 或 reciprocal 产品残留，所有
  Normalize executor 仍使用 Exact run-time divide，Recipe 仍为 contract 1；
- 最小产品边界冻结为私有 prepared payload/shared arithmetic helper、Planner/Recipe
  identity，以及 staged、packed、YUV、quantized、NEON vector/tail/padding 全部消费者；
  `operations.h`、公开 `info.h`、Quantize、geometry 和 Core/Imgproc 不修改；
- 新 fingerprint 将用独立字段序列 calculator 先重现 Exact golden
  `10752893683202642629`，再冻结 contract 2/tag golden，并验证相同 inverse 也不能抹掉
  原始 stddev bits 的身份差异；
- 正确性测试将复用现有 Pipeline target，并新增独立 reciprocal oracle；不会新增一次性
  产品 target。N0 baseline 未冻结前，这些 patch 仍保持未执行。

2026-08-22，Exact baseline commit-readiness 只读审计完成：

- 未发现任何 Fast/reciprocal 产品残留；当前 scalar、packed、YUV、quantized、NEON
  vector/tail/pad 仍为 Exact，Recipe contract/golden 仍为 1/
  `10752893683202642629`；
- baseline 必须原子纳入未跟踪但已被产品/测试引用的 `linear_interpolation.hpp` 和
  `linear_block_plan_test.cpp`，以及 Linear L0--L7、dated evidence、Fast 回退记录、N0
  文档与完成后的 cross-revision harness，不能只提交 tracked diff；
- 修正 `doc/README.md` 中 Linear 权威证据索引为 v3 raw sessions / v5 aggregate；其余
  Markdown 引用和 JSON 解析通过，未发现 `.tmp` 或一次性诊断源码。

2026-08-22，N0 cross-revision benchmark harness 初版完成：

- 新增 `pipeline_normalize_cross_revision_decision.json`，冻结 PF1--PF6、hot/64 MiB
  streaming、20/50/15、7 session AB/BA、零重试、CV/median/CI/p95、双 ARM Linux 和
  external assembly/model-quality/equivalent-OpenCV gates；
- 新增维护脚本 `pipeline_normalize_cross_revision.py`，提供
  `orchestrate/produce/report/self-test`；强制 clean full commits、分离 build、相同 harness、
  raw attempt 保留、不可覆盖和 report bundle 失败清理；
- Pipeline compare schema v4 为所有实现记录实际 `numeric_contract`，fused 行额外记录
  Recipe id/version/fingerprint；Exact 与 reciprocal 使用各自独立 oracle，OpenCV backend
  也按同一合同选择 divide 或 prepared reciprocal multiply；
- producer 从每行 15 个 `samples_ms` 重算 min/p50/p90/p95/max/population CV，report 不信任
  CSV 汇总字段；缺失 assembly、model-quality 或等价 OpenCV evidence 时 release 固定为
  `blocked`；
- 根级复核通过：Release compare 增量构建、cross-revision self-test、quick compare、
  PF1--PF4 filter CTest 共 3/3，schema v4 Exact smoke、历史 schema v3 reporter 兼容、
  Pipeline 53/53、header/ODR/zero-allocation、文档检查与 `git diff --check`；
- 正式 campaign 尚未运行，因为 Exact baseline 还没有干净 commit/worktree；该门禁不能用
  当前 dirty source fingerprint 或现有 build binary 代替。

2026-08-22，N0 harness 独立红队审计与加固进行中：

- 红队发现初版 cvh oracle 仍使用 `1e-5` 容差，可能吞掉 Exact/reciprocal 常见的 1-ULP
  差异；schema v4 已追加 `oracle_contract/oracle_checksum/oracle_match`，三个 cvh 实现改为
  对完整 contract-selected oracle 逐 bit 验证；OpenCV 从其实际 U8 geometry buffer 独立
  验证 Normalize，几何差异仍由原冻结容差单独处理；当前 Exact PF1--PF6、hot/streaming
  共 48 行已验证 checksum 与各自 bitwise oracle 完全一致；
- 红队发现外部门禁原先只信任 JSON 声明。reporter 已改为 schema-v2 envelope，统一绑定
  decision、candidate commit/source、harness、manifest、tool 与真实 artifact SHA；assembly
  逐正式设备绑定 binary/disassembly/audit 和全部 Normalize scope，模型质量绑定并重算
  dataset/model/threshold/result，等价 OpenCV 逐设备绑定 raw schema-v4 session 与 formal
  aggregate/metadata/report 并重算家族门槛；
- 红队发现 AB/BA 的 `process_order` 只是复制声明，未由 reporter 读取 `attempt.json` 证明。
  当前已把 7 个 attempt record、14 份 evidence 的真实调用顺序和 hash chain 纳入
  `campaign-complete.json` 双向校验；standalone producer 永久只能生成 diagnostic evidence；
- 第二轮红队进一步发现 raw CSV 可被 evidence 缓存汇总遮蔽、自由 device label 可伪造双
  设备、CMake identity 未覆盖 Release flags/source worktree，以及可在多套 campaign 后择优
  提交。reporter 现在从绑定 raw CSV/metadata 重算每行；build identity 绑定
  `CMAKE_HOME_DIRECTORY`、compiler/toolchain SHA 和完整关键 flags；双设备门槛改用系统
  machine/board 派生的 physical/class fingerprint；decision harness 补入直接编译的
  `benchmark_csv.h`；
- formal 测量新增预运行 registry：先在两台 ARM Linux 设备生成 probe，再冻结恰好两个
  campaign、硬件 fingerprint 和输出路径 token；orchestrate/report 必须消费同一 registry
  的完整 slot 集。registry SHA 仍必须在首次测量前发布或进入不可改归档，因为本地工具无法
  证明操作者没有隐藏另一份未提交 registry；
- 当前 self-test 已加入 physical relabel、Release flags、缺失/换序 attempt、standalone、
  broken chain、选择性提交 registry slot 和 malformed raw CSV 等拒绝负例；最终独立复审
  与全部 CTest/docs gate 通过前，初版 harness 仍不标记完成；
- PF1--PF6 只覆盖 packed F32，不能替代 N3/N4 对 15/16/17、31/32/33、tail、padding、
  NV12/NV21、quantized 和 forced dispatch 的独立 reciprocal oracle 门禁；这些完成条件不因
  benchmark 的 bitwise 通过而提前关闭。

2026-08-22，N0 最终红队复核发现 assembly evidence 仍有阻断项：

- 当前 schema-v2 envelope 已能绑定真实 candidate binary、disassembly、audit 与 tool 文件
  SHA，但 reporter 仍信任 audit JSON 自报的 symbol 集合和零指令计数；构造任意
  disassembly、空 symbol 列表和全零计数仍可得到 `pass`；
- 这不会改变当前 Exact 产品结果，但会使 N3/N6 的“Normalize 热区无 `FDIV/FRECPE/FRECPS`”
  证据不可证明；必须让维护脚本从绑定 binary/disassembly 独立重算 symbol coverage 和禁止
  指令计数，并加入伪造 disassembly、空 symbol、错误指令计数负例后，才能关闭 N0 harness；
- 同轮还复现了两个 external gate 自证循环：OpenCV gate 会校验 raw 文件却直接信任
  aggregate CSV 的 speedup，可用真实 raw 0.1x 加伪 aggregate 2.0x 通过；model-quality gate
  允许同一提交包同时自定 threshold 并自报 result。OpenCV 必须从 raw samples 重算全部
  session/aggregate/family 门槛；model/dataset/threshold/evaluator 身份必须在运行前 registry
  冻结，无法由维护脚本独立重算或由预冻结可信 evaluator 证明时只能保持 `blocked`；
- source attribution 也尚未闭环：当前只要求两个 clean commit 不同和 harness 相同，未证明
  Exact baseline 是 reciprocal candidate 的祖先，也未约束两者差异只属于 Normalize 合同；
  必须绑定可重算的 ancestor/diff/changed-path 证据并校验跨角色 kernel、route、ISA 和结构
  等价，否则收益不能归因于 reciprocal；
- physical device fingerprint 不能由 `/etc/machine-id` 单独构成，device class 也不能把可变
  logical CPU count 混入身份。formal 必须有 DMI/device-tree/SoC serial 等硬件根；machine-id
  只作辅助审计；OpenCV raw metadata 还必须绑定同一 campaign 的硬件 fingerprint，防止同一
  bundle 被复用于两个设备声明；
- 最新基础门禁仍通过：Python 语法与 self-test、Release compare 增量构建、三项 targeted
  CTest 3/3、文档检查和 `git diff --check`；这些 PASS 不能覆盖上述红队阻断。

2026-08-22，N0 最终红队阻断已关闭，harness 实现完成：

- assembly gate 不再尝试相信外部 audit 的自报 symbol/count；在 N3 的 binary-derived
  verifier 落地前，任何 `status=pass` 都被 decision 与 reporter 明确拒绝。model-quality
  同样在 model/dataset/threshold/evaluator 预冻结前 fail-closed。两者当前只能使 release
  保持 `blocked`，不能伪造完成；等价 OpenCV 是当前唯一启用的 external validator，并从
  raw `samples_ms` 独立重算 p50、CV、session ratio、aggregate 和 family gate；
- baseline/candidate 必须来自同一 Git lineage，baseline 是 candidate 祖先；registry 绑定
  完整 binary diff/hash 和 Normalize changed-path allowlist，report 还逐 case/cache 比较
  kernel、route、observed ISA、fallback 和结构指标，仅放行预期的数值合同、Recipe identity
  与 checksum 变化，因此性能差异可以归因到本合同迁移而不是夹带产品修改；
- formal device identity 只接受 DMI/device-tree/SoC serial 等硬件根，machine-id 只作辅助
  记录；预运行 registry 精确冻结两台设备、两个 campaign、source pair 和输出路径，7 个
  attempt/14 份 evidence 由实际 AB/BA 调用顺序形成 hash chain，standalone producer 永久
  只能生成 diagnostic；
- internal campaign 的 CSV/metadata/stdout/stderr 现在一次读取为不可变 bytes snapshot，
  同一份 bytes 同时负责 SHA-256 与解析，消除了“先验 hash、后重读路径”的内容分裂；对应
  self-test 会在 snapshot 后替换路径内容，证明旧 snapshot 仍稳定且新的 path verification
  拒绝替换内容；
- compare runner 的输出目录合同明确为 runner 独占。CSV/metadata 使用同目录随机名独占
  创建，拒绝 symlink/reparse，flush/fsync 后按文件 identity 复核并 hard-link no-replace
  发布；metadata 先发布、CSV 最后作为完成标记，异常回滚只删除 identity 仍匹配的自有
  文件。固定 `.tmp` 悬空链接和 final 悬空链接均有维护型 CTest，独立代码复核未再发现
  P0/P1；
- 冻结 decision 的 sampling、OS/arch、双设备、source、numeric、assembly scope 和 harness
  常量均有弱化负例；权威 Linear v3 raw sessions 重新聚合后与现有 v5 aggregate 字节一致，
  保持历史证据兼容；
- 最终复跑通过：Python `py_compile` 与 cross-revision self-test；Release compare 构建；
  compare/case-filter/output/cross-revision CTest 4/4；Pipeline label 4/4、完整 Pipeline
  53/53；文档检查和 `git diff --check`。产品头、Recipe 与 executor 在整个 N0 中仍保持
  Exact Normalize。

当前提交将冻结的是产品 Exact baseline，不是最终 formal measurement baseline。N3 真正
落地 binary-derived assembly verifier 后，必须先从本 Exact baseline 建立一个仅增加相同
harness 的 measurement baseline，再让 reciprocal candidate 基于该 revision 叠加产品差异，
从而同时满足 identical-harness 与 ancestor/diff 门禁；不得把当前 fail-closed harness 与
未来 candidate 直接拼接成正式 A/B。

## 1. 产品边界

| 区域 | 唯一数值合同 | 明确禁止 |
| --- | --- | --- |
| Core / Imgproc | 继续保持 OpenCV-compatible Exact divide 和既有 differential contract | 不因 Pipeline 优化修改基础算子结果 |
| Pipeline Normalize | `prepare()` 计算 binary32 reciprocal；`run()` 固定 subtract-then-multiply | 不提供 Exact/Fast mode，不按 CPU/shape/output dtype 偷换语义 |
| Quantize | `q = saturate(round(real_value / scale) + zero_point)` | 不把 `/ scale` 改成 reciprocal multiply，不改变 half-away/saturate |
| Resize / Letterbox / Transform | 坐标、scale、尺寸、padding 和逆变换继续使用当前 Exact 公式 | 不把任何几何 `/` 批量替换为 reciprocal |
| ModelInputRecipe | 生成与普通 Pipeline 相同的 ordered IR 和相同 Normalize 语义 | 不新增 `ModelInputRecipeV2`、`normalize_mode` 或 Recipe 私有算术 |

本计划只改变 `PipelineOperationKind::Normalize`。名称相似的 YUV range conversion、颜色
matrix、resize interpolation、统计 mean/stddev、Quantize 和 Core `divide` 都不在替换范围。

## 2. 公开 API：只有一种写法

普通 Pipeline 保持现有 fluent API：

~~~cpp
const auto plan = cvh::pipe(input_desc, output_desc)
    .resize(width, height, cvh::Interpolation::Linear)
    .color(cvh::Color::RGB)
    .normalize(mean, stddev)
    .layout(cvh::Layout::NCHW)
    .prepare();
~~~

模型输入 Recipe 保持同一个类型和入口：

~~~cpp
cvh::ModelInputRecipe recipe;
recipe.input = input_desc;
recipe.output = output_desc;
recipe.mean = mean;
recipe.stddev = stddev;

const auto plan = cvh::recipes::modelInput(recipe).prepare();
~~~

不得新增以下用户概念：

- `NormalizeMode`；
- `ExactDivide` / `FastReciprocal` 枚举；
- `normalize(..., mode)` overload；
- `ModelInputRecipeV2` 或 `recipe.normalize_mode`；
- 依据 dispatch、ISA 或最终 dtype 自动选择不同 Normalize 公式。

Recipe 仍然只是快捷构造器。相同 descriptor、操作顺序和参数的普通 Pipeline 与 Recipe
必须得到相同的逐元素输出；Recipe 只额外提供 predicate、执行组、workspace 和性能保证。

`PipelineInfo::recipe_contract_version` 是现有只读审计元数据，不是 Recipe 的输入字段或
用户可选版本。本次迁移会自动更新该元数据，但不会出现两套可供用户选择的 API；详见
第 4 节。

## 3. 冻结数值合同

### 3.1 Normalize 的舍入点

每个 active parameter 在 `prepare()` 计算一次：

~~~text
inv_stddev[c] = round_f32(1.0f / stddev[c])
~~~

每个运行时元素固定执行：

~~~text
centered = round_f32(value - mean[c])
output   = round_f32(centered * inv_stddev[c])
~~~

实现和编译器都不得把它改写为：

~~~text
value * inv_stddev[c] + bias[c]
~~~

也不得把 subtraction/multiply 合并为 FMA，不得使用 `vrecpe`/`vrecps` 近似 reciprocal，
不得在逐像素循环重新计算 `1.0f / stddev[c]`。标量、NEON、tail、letterbox padding、
packed/YUV、staged/fused 必须消费同一份 prepared reciprocal。

支持环境使用默认 IEEE-754 binary32、round-to-nearest-ties-to-even 和 gradual underflow。
库不在 `prepare()` 或 `run()` 中修改调用者的浮点环境；改变 rounding mode、启用
flush-to-zero/denormals-are-zero，或使用 `-ffast-math`、`-Ofast`、
`-ffinite-math-only` 等允许重关联/删除特殊值语义的构建，不属于本合同。发布门禁必须包含
`-ffp-contract=off`，并检查正常 Release 编译没有把两步运算折叠成 affine/FMA。

### 3.2 参数域和错误

首批支持面冻结为：

- builder overload 的参数容器容量继续为 `1..4`，但成功 `prepare()` 仍要求 count 为 1
  或当前图像通道数；当前 Supported Gray/BGR/RGB 输入因此实际只接受 1 或 3，
  ModelInputRecipe 同样只接受 1 或 3；单参数按通道广播；
- active mean 必须 finite；
- active stddev 必须 finite、非零且 normal；
- `round_f32(1.0f / stddev)` 也必须 finite 且 normal；
- 正负 normal stddev 都合法；`±0`、subnormal、NaN、Inf、reciprocal overflow 或
  reciprocal subnormal 在 `prepare()` 明确失败；
- `run()` 不重新验证参数，不静默回退到 divide。

普通 Pipeline 的非法 Normalize 参数由 `tryPrepare()` 报
`PipelineStatusCode::InvalidOperation`，stage 为该 Normalize 的 ordered stage index；
Recipe 在构造 ordered Pipeline 前失败时同样报 `InvalidOperation`，stage 为 `-1`。异常
入口继续抛既有 `cvh::Exception`。N1 必须让普通 Pipeline 与 Recipe 使用同一个参数判定，
不能保留当前一条只检查 zero、另一条检查 finite 的分裂。

该参数域比当前通用 Exact Normalize 更窄，是本次单一合同迁移的一部分，必须进入错误
测试和迁移说明。若未来确有极端 stddev 需求，应单独评估，不通过隐藏 fallback 破坏
同一操作的固定语义。

### 3.3 Normalize 后接 Quantize

canonical 量化链的新整体语义为：

~~~text
inv_stddev = round_f32(1.0f / stddev)
centered   = round_f32(value - mean)
normalized = round_f32(centered * inv_stddev)
q = saturate(round(normalized / scale) + zero_point)
~~~

这里 Quantize 对它收到的 F32 输入继续执行当前
`round(double(real_value) / double(scale)) + zero_point`，其 `/ scale`、
half-away-from-zero、zero point、NaN/Inf 和 saturation 合同完全不变。但 reciprocal
Normalize 的微小差异可能穿过量化 `.5` 边界，因此最终 U8/S8 相对旧 Exact Pipeline
可以改变。canonical PF 参数中已观察到 1-ULP Normalize 和 1 个量化单位的例子，但本计划
不对任意 mean/stddev/scale 作“最多 1 ULP”或“最多 1 个量化单位”的全局保证。

禁止根据“后面是否存在 Quantize”把 Normalize 偷偷切回 divide。普通 Pipeline、Recipe、
staged reference 和 fused direct-store 必须按上述同一顺序产生新的量化 golden。

### 3.4 U8 resize/YUV 边界保持不变

现有 canonical 顺序仍然是：

~~~text
sample/interpolate
  -> P0-compatible saturate/round to U8
  -> channel mapping
  -> reciprocal Normalize
  -> optional Exact Quantize
  -> layout/store
~~~

不得借本计划把 U8 resize、YUV-to-RGB 或 padding 改成连续 F32 域融合。Linear/Nearest
坐标、U8 round/saturate、ColorSpec 和 YUV matrix/range/chroma sampling 继续使用当前合同。

### 3.5 Core/Imgproc 和几何隔离

以下公式必须由独立反例锁住，确保文本级“批量替换除法”无法进入产品：

- Core/Imgproc `divide`、Core `normalize` 及其 sibling OpenCV differential 结果；
- resize coordinate table、Linear `x0/x1/wx` 和 exact-2×/3× predicate；
- letterbox `scale`、half-up resized dimension、padding 和 `PipelineTransform`；
- YUV limited-range 的 `255/219`、`255/224` 及 chroma 几何；
- Quantize 的 `real_value / scale`。

## 4. 兼容性、Recipe 和 fingerprint

这是一次有意的 Pipeline 数值结果迁移，而不是 bit-exact 内部优化：

- `.normalize(mean, stddev)` 的签名和操作顺序不变，但部分 F32 bit pattern 会变化；
- Normalize→Quantize 的 U8/S8 输出可能变化；具体幅度由参数和独立新 golden 决定；
- Core/Imgproc、几何和不包含 Normalize 的 Pipeline 不得变化；
- 旧 Exact benchmark/checksum 继续作为历史 baseline，不得改写成新结果；
- 所有 prepared Plan 必须由新头文件重新 `prepare()`，不承诺跨源码版本复用内部 Plan。

不向 `ModelInputRecipe` 增加可选版本或 mode。现有 Recipe id 保持稳定；现有只读
`recipe_contract_version` 在新合同下固定为 `2`，但不参与用户选择，也不产生另一套 API。
用户文档只描述“当前 Pipeline Normalize reciprocal 合同”，不要求用户理解或选择 v1/v2；
该整数只用于阻止报告、缓存和诊断工具把两种可观察结果误认为同一合同。彻底删除该字段会
造成公开 aggregate 布局破坏，不属于本计划。

`recipe_fingerprint` 必须加入一个稳定的内部 Normalize arithmetic tag，使相同 Recipe
参数在合同迁移前后得到不同 fingerprint。tag 只描述公开语义，不包含 ISA、kernel kind、
prepared reciprocal bit pattern、table bytes 或当前设备；原始 mean/stddev F32 bits 继续
参与 hash，派生 inverse 不单独参与。新的 golden 必须不同于 Exact golden
`10752893683202642629` 和旧双模式实验的 Fast golden；F32/U8/S8 checksum 在 N4 冻结。

## 5. IR、planner 和执行器设计

### 5.1 Prepared data

在 Normalize 对应的 `PipelinePlannedStage` 中按值保存：

~~~text
prepared_normalize
  inv_stddev[4]
~~~

active count 继续读取同一个私有 planned operation，不重复存两份状态。inverse 数组的
四个 lane 都确定性初始化，只有 active lane 执行 divide；inactive lane 不参与结果。该
固定数组属于 `PipelinePlannedStage` 的内联状态，不计入 `prepared_table_bytes`；该公开观测继续只
统计动态坐标、权重和 block-table logical payload，现有 16/48-byte 等 golden 不因本迁移
改变。Plan 成功后 reciprocal 只读；它不放在 Workspace，不持有外部参数指针，prepared
run 不做分配或 lazy 初始化。

### 5.2 Planner

Planner 负责：

1. 验证 mean/stddev 和 reciprocal 参数域；
2. 用 binary32 divide 生成每个 active reciprocal；
3. 把相同 prepared data 交给 staged/fused/scalar/NEON executor；
4. 更新 fingerprint semantic tag，保持既有 prepared-table 观测合同；
5. 保持几何表、Quantize 参数和 operation 顺序不变。

IR 中没有 numeric policy 或 mode；executor 中没有 Exact/Fast runtime branch；不能因为
optimization OFF、forced scalar、NEON 不可用或 predicate 未命中而改变数值公式。
“prepare 计算一次”冻结的是最终 Plan 只保存一份 reciprocal、`run()` 不重算；Recipe 为了
在构造 ordered Pipeline 前保持 `stage=-1` 的配置错误合同，可以用同一 helper 做一次临时
参数判定，Planner 随后生成 Plan 的唯一持久 payload。该验证不进入逐帧路径。

### 5.3 Executor 覆盖

N2/N3 必须覆盖现有全部 Normalize 消费者：

- standalone scalar U8/F32 Normalize；
- packed scalar fused 与其 256-entry U8-derived LUT；
- scalar quantized packed fused；
- scalar NV12/NV21 F32 和 quantized fused；
- ARM NEON nearest-x2、Linear exact-2× NCHW/NHWC、Linear exact-3× NCHW；
- vector tail、letterbox content/padding 和 forced-NEON scalar fallback。

公共 kernel 名无需添加 `-norm-recip` 后缀，因为产品只有一种 Normalize 语义。`explain()`
和 benchmark `algorithm_path` 应记录 `normalize=prepared-reciprocal`，但 `PipelineRoute`
继续只表达实际 ISA，candidate/actual kernel 继续表达执行内核而不是用户模式。
benchmark metadata 还必须记录稳定的
`numeric_contract=pipeline-normalize-prepared-reciprocal`；若 kernel 名沿用，旧/新证据必须
靠 revision、contract metadata 和 fingerprint 隔离，禁止混合聚合。
现有 route 中的 `map=exact2` / `map=exact3` 只表示几何倍率，不能因 Normalize 不再使用
divide 而改名。

## 6. 分批实施

### N0：合同同步和 Exact baseline 冻结

- 把本文件加入文档索引；
- 同步总设计中的 Normalize 公式、Recipe 等价、Supported 数值表和正确性章节；
- 在 P1 历史计划追加“后续合同迁移”指针，不改写原 Exact 完成记录；
- 更新性能计划，使 OpenCV equivalent baseline 也按 subtract-then-multiply 表达 Pipeline
  Normalize，而不是拿不等价的 divide 结果比较；
- 在产品改动前先落 benchmark-only 的跨 revision producer/orchestrator/reporter 和机器可读
  decision manifest；Exact 与 candidate revision 必须编译字节一致的 harness，产品 binary
  不提供 mode、宏或环境变量切换数值语义；
- decision manifest 在测量前冻结设备/case/cache、正式 session 数、最大重试次数、CV、
  median/CI/p95、数值/模型质量、baseline/candidate identity、自动 pass/fail 与停止条件；
- 当前工作区含未提交 Linear L0--L7 成果。正式 Exact baseline 必须先形成干净、可重建的
  commit，再建立独立 baseline worktree/build；dirty source fingerprint 只能用于开发诊断，
  不能替代正式 revision；
- 冻结 Exact full commit/source-state、harness/manifest hash、测试/compare binary SHA、
  编译器/flags/CMake、CPU/OS/OpenCV build identity、Recipe v1 golden
  `10752893683202642629`、PF checksum/kernel/route/ISA 和 Exact Normalize `FDIV` 汇编；
- candidate commit 只包含 reciprocal 产品合同、测试和对应文档变化，不得修改已冻结 harness；
  两个 build identity 分离，不能用 candidate 增量构建覆盖 baseline binary。

### N1：Prepared Normalize 与 fingerprint

- 增加紧凑的 prepared reciprocal payload；
- prepare-time 验证并计算 active reciprocals；
- 加入内部 arithmetic fingerprint tag，冻结新 golden；
- 不改变公开 builder/Recipe 字段和 overload。

### N2：Scalar、fused、YUV 和 quantized

- 先改独立 scalar stage，并用独立 oracle关闭参数/特殊值；
- 再改 packed scalar LUT、YUV 和 quantized direct-store；
- 所有路径复用同一 subtract-then-multiply helper或同一明确表达式；
- 量化测试同时证明 Normalize 已迁移且 Quantize `/ scale` 未变化。
- fused quantized 路径必须先得到按 binary32 舍入的 normalized F32，再调用现有 Exact
  Quantize helper；禁止把 `inv_stddev` 与 `scale` 合并成单一乘数。

### N3：ARM NEON

- 使用 `vsubq_f32` 后 `vmulq_f32`；
- 不使用 approximate reciprocal，不在循环内读取策略；
- vector/tail/padding/scalar fallback 共用 prepared reciprocal；
- 汇编逐 kernel 证明 normalize 热路径 `FDIV=0`、`FRECPE/FRECPS=0`，且无新增 call/spill。

### N4：正确性和 Recipe 等价

- 普通 Pipeline 与 Recipe 同链逐元素一致；
- Scalar/forced NEON/Auto、vector/tail/pad 逐 bit 一致；
- 更新 F32 与量化 golden，保留旧 Exact 差分作为迁移证据；
- Core/Imgproc、Quantize、几何、YUV 和 Linear descriptor 反例全部通过；
- 同一个 immutable Plan 的多线程并发与独立 workspace 结果一致。

### N5：发布级门禁

- ARM Release 完整 Pipeline；
- `CVH_ENABLE_OPTIMIZATION=OFF`；
- ASan/UBSan；
- `-ffp-contract=off`；
- header compile、ODR、zero-allocation、独立 install consumer；
- x86_64 compile/link，无 OpenCV 产品依赖；宿主无 Rosetta 时不伪造运行结果；
- `scripts/check_header_only_contract.sh`、`scripts/check_docs.sh`、`git diff --check`。

### N6：性能和边缘设备证据

公共产品不保留 Exact/Fast 双路径。A/B 使用两个可追溯 build identity：

1. N0 冻结的 Exact baseline binary；
2. 相同 runner/manifest/toolchain 的 reciprocal candidate binary。

session 按 AB/BA 交替进程顺序，双方都预先 prepare、复用输出和 ring；输出分别对各自独立
oracle 校验，因为合同迁移后 checksum 本来就不同。Apple M5 只作为开发机诊断；正式
“边缘设备优势”仍要求上位计划中的至少两类 ARM Linux 设备、固定 governor/affinity、
hot/至少 64 MiB streaming。跨 revision 正式 A/B 至少 5 个 session，默认 7 个，并对对齐
session 的 Exact/Candidate p50 做 deterministic paired bootstrap；两类设备必须分别通过，
不能跨设备平均掩盖失败。

已失败的双模式实验门槛和 dated evidence 不删除、不改写，也不因本计划降低：

- reciprocal 相对 Exact 的 `1.10×` median / `1.05×` CI 下界仍是“Normalize 算术本身
  有显著收益”的话术门槛；
- 每行 CV 不超过 3%，candidate p95 相对 Exact 不得回退超过 2%，另一 cache mode 和 PF3
  等负对照继续满足上位 non-regression floor；
- Pipeline 相对 OpenCV 的 `1.20×` median / `1.10×` CI 下界和 PF1–PF6 家族规则不变；
- 若只证明 `FDIV` 被移除但没有达到时间门槛，只能报告指令与数值合同变化，不能宣称
  显著加速；
- OpenCV baseline 必须实现同一个 prepared reciprocal Normalize，不能用不等价 Exact
  divide 为 cvh 制造优势；这不改变 OpenCV Core/Imgproc 自身的 Exact API 合同；
- 所有 raw attempt 都保留；重跑次数服从预先冻结的上限，不得选择性删除 PF3/PF6、替换
  unstable session、跨设备平均或把旧 diagnostic 重标为 formal；源码或 binary 变化后整套
  重跑；
- Apple M5 上已失败的旧 R4 永久保持 fail。取消 mode 不改变相同 reciprocal 热循环，M5
  只能重新形成兼容/non-regression 证据，不能据此宣称通用性能收益。

本计划由用户明确选择单一 Pipeline 语义，因此 N6 性能门槛决定可发布的话术，不重新制造
公开 Exact/Fast mode。若出现稳定性能回退、代码体积/寄存器压力或端到端模型质量问题，
或两类真实边缘设备未分别通过预先冻结的门槛，N6 不得标完成；必须保存失败证据并重新做
产品决策，不能静默修改数值合同或只挑唯一获益 case。

### N7：文档和支持面收口

- 将 reciprocal Normalize 写入总设计和 README 当前行为；
- 给出 canonical U8-derived 参数中已测得的 1-ULP/1-quantized-unit 示例，同时明确任意
  F32/scale 没有全局“最多 1”的保证；
- 更新 Recipe fingerprint/checksum、benchmark index 和 dated report；
- 将旧 Fast v2 报告保持为“已拒绝的双模式实验”，避免与新的单一合同混淆；
- 只有代码、测试、汇编、性能证据和文档一致后，才把本计划标记完成。

## 7. 正确性矩阵

### 7.1 Normalize arithmetic

- 有效 count 1/3，正负 normal stddev、`stddev=1`、2 的幂和 3/5 等非精确 reciprocal；
  builder 的 count 4 只做 API/compile 容量检查，并在当前 1/3-channel 产品输入上验证
  `prepare()` 拒绝不匹配 count；
- PF 三组 mean/stddev 对 U8 `0..255` 全域枚举，并保留旧 Exact 的
  `45/89/80` 个 bit-difference 迁移记录；
- 独立 oracle 锁定先 subtract、后 multiply，阻止 affine/FMA 重排；
- reciprocal finite/normal 上下边界；stddev `±0`、subnormal、NaN/Inf、reciprocal
  overflow/subnormal 明确拒绝；
- F32 输入的 `±0`、subnormal、NaN、`±Inf`、underflow/overflow 传播；finite 输入在相同
  dispatch 间逐 bit 一致，NaN 只冻结分类而不承诺 payload bits；不使用旧 Exact 结果充当
  唯一 oracle，也不对任意 F32 宣称全局 1-ULP 上限。

### 7.2 Pipeline path

- packed BGR/RGB、Gray staged、NV12/NV21；
- Nearest/Linear、resize/letterbox、NCHW/NHWC；
- padded stride、ROI、unaligned data、15/16/17 和 31/32/33 vector tail；
- ScalarOnly、NeonOnly、Auto、optimization ON/OFF；
- letterbox pad 值与 content 使用同一 reciprocal；
- prepared run 0 allocation、Plan immutable、多线程共享 Plan。

### 7.3 隔离反例

- Normalize→Quantize 的 half-away threshold：新字节按 reciprocal oracle，Quantize
  `/ scale` 若被乘 reciprocal 替换必须失败；
- letterbox `6×27 -> 7×33` 保持当前 resized dimension/transform bit pattern；
- resize `21 -> 7` 保持 exact-3×、`wx==0` 和 descriptor predicate；
- Linear FMA/rounding、YUV range/chroma、Core/Imgproc divide differential 不变化；
- 不含 Normalize 的普通 Pipeline 输出、kernel 和 route 保持原值；ModelInputRecipe
  canonical chain 必含 Normalize，因此其 version/fingerprint/checksum 按新合同更新。

## 8. 停止条件

出现以下任一情况，不得进入下一批：

- 公开 API 出现 mode、版本选择或另一套 Recipe 类型；
- 普通 Pipeline 与 Recipe 对相同 ordered chain 结果不同；
- scalar/NEON/tail/padding/fallback 不满足同一 reciprocal oracle；
- Quantize、Core/Imgproc、YUV range 或任一几何除法被改变；
- optimization OFF 或非 ARM 编译变回 Exact divide；
- prepared run 新增堆分配、Plan 可变状态或外部参数生命周期依赖；
- 为获得性能放宽数值门槛、删除慢 case、隐藏 fallback 或省略 layout/store；
- 未冻结当前 Exact baseline 就开始覆盖产品实现。

## 9. 当前下一步

N0 的合同、文档、decision manifest、cross-revision harness、最终独立复审和全门禁复跑
均已完成。下一步必须先把当前完整的 Linear L0--L7、Fast 回退证据和 N0 文件形成干净
Exact product baseline commit，再从该 revision 建立独立 baseline worktree/build 并冻结
source/binary identity。仓库规则禁止在用户未明确要求时自行 commit，因此 N0 当前停在该
授权边界；获得授权并完成基线后才开始 N1 prepared reciprocal 产品实现。N3 的正式
assembly verifier 将通过共同的 harness-only measurement baseline 进入 Exact/candidate 两侧，
不会破坏 identical-harness 或 ancestor/diff 合同。
