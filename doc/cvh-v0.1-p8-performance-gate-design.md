# cvh v0.1 性能门槛评审与处理方案

2026-12-17 · G1–G6 已执行。`6117e29` 的正确性验证通过，整体性能门槛未通过。

**保留逐用例、逐轮 8% 的限制。** [双平台结果](../benchmark/opencv_compare/results/2026-12-17-p8-followup/README.md)
中，M5 和 EPYC 9V45 各有 27 和 9 个用例至少五轮超限。分组在同程序试验中使单向超限
从 146 项增至 290 项，未用于正式放行。短调用可以校准后另测，正式零计时仍阻断。
[执行记录](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)追踪每步提交，
[G6](cvh-p8-g6.md)记录测量、复核和未解决的问题，[发布计划第 7 节](cvh-v0.1-release-readiness-and-next-stage-plan.md)维护放行条件。

第 1、2 节与附录保留设计时的历史证据。当时的候选是 `742cfe4`。
最先调查 M5 全零 `findNonZero` 和 Xeon 8370C 的两项 `reshape`，前者每次多约 6.33 µs，
后两者每次多约 58 ns。第 3 至 5 节说明报告器、测量方案和实施顺序。

## 1. 为什么 CI 成功，发布条件仍未满足

| 问题 | 现行规则与证据 | 决策 |
| --- | --- | --- |
| 行为是否正确 | 支持范围内通过上游差分、优化开关、强制调度、ROI 与尾部测试 | 正确性失败直接阻断。性能收益不能抵消结果变化 |
| 相比 cvh 基线是否变慢 | [内部判定](../benchmark/common/benchmark_report.py)对每个可比用例执行 `candidate_ms / baseline_ms - 1.0 > 0.08`，缺项也报错 | 保留每轮失败。几何均值和复现次数都不能覆盖原判定 |
| 采集是否完成 | [测量脚本](../scripts/measure_candidate.sh)保存内部退出码 1 后继续收集，最终可以成功退出 | [Linux 工作流](https://github.com/zihaomu/cvh/actions/runs/49505827166)成功仅表示采集完成。发布检查必须单独读证据 |
| 与 OpenCV 相比如何 | [产品 Auto、UI 与 Scalar](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/README.md)各 369 个可对照用例，Auto 的 OpenCV/cvh 耗时几何均值为 M5 0.8698、Xeon 0.7294 | 这是竞争力指标。分开记录算法、调度与实际观测到的 ISA，不能据此判断本次改动是否回退 |
| 能否宣称端到端加速 | [Pipeline 专项](pipeline-performance-proof-plan.md)及[聚合脚本](../scripts/report_pipeline_proof.py)独立判定 | 单项要求各次比较双方 CV ≤ 3%、加速中位数 ≥ 1.20×、95% 区间下界 ≥ 1.10×、另一缓存模式中位数 ≥ 0.90×。家族与设备结论另行验收 |

[通用基准说明](../benchmark/readme.md#profiles-and-gates)中 stable 快路径约 5% 是建议值。
P8 已执行的是 8%，已有专项的更严格约束继续有效。发布清单要求重要 Core/Imgproc 用例没有未解释的回退，
目前不具备勾选条件。阶段评审、发布授权和对外性能宣称分别记录。

## 2. 回放结果

复用 2026-12-15 的四份归档。A 为 `5aded64`，B 为每版候选。同机 Release、单线程、stable 输入，
预热 2 次，每次采样调用 20 次，取 5 个样本的中位数。Core 716 项、Imgproc 204 项，另有 1 项
`INTER_CUBIC_OUTSIDE_ACCEPTED_CONTRACT` 明确标为不支持。四版各有 M5 六对、Linux 三对。
用历史公式重算 72 份分套摘要，计数及前 20 项一致，其中 70 份出现超限。这个数字按套计数。

### 相同程序也会出现超过 8% 的波动

M5 六轮依次是 AB、BA、AB、BA、AB、BA。核对主测与补测的四个二进制摘要后，在 A 内部和 B 内部
分别比较第 1/2、3/4、5/6 轮。每组用较大耗时除以较小耗时，大于 1.08 记为一次明显波动。
每版有 920 × 2 × 3 = 5,520 对，非正耗时单列。这些是历史重复测量，不能直接当作独立误报率。

| M5 候选 | 同程序波动超过 8% | 任一轮计时无效的用例 | 0 次超限 | 1–4 次超限 | 5–6 次超限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4e86ab1](../benchmark/opencv_compare/results/2026-12-15-p8-f32/README.md) | 1,321 / 5,518（23.9%） | 1 | 654 | 259 | 6 |
| [57a4df8](../benchmark/opencv_compare/results/2026-12-15-p8-rows/README.md) | 3,562 / 5,519（64.5%） | 1 | 252 | 657 | 10 |
| [898c8e0](../benchmark/opencv_compare/results/2026-12-15-p8-squares/README.md) | 1,269 / 5,517（23.0%） | 1 | 585 | 330 | 4 |
| [742cfe4](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/README.md) | 1,869 / 5,518（33.9%） | 1 | 613 | 302 | 4 |

后四列按 A 与 B 对照的用例计数，先单列无效项，每行合计 920。最新 M5 各轮原始超限数为 61、44、39、142、68、128。
Linux Xeon 8370C 为 58、47、20。新旧平台、不同型号 CPU、不同基线都单独判定。

短调用受测量条件影响更明显。最新 M5 的同程序对照按两次中较短的耗时分组，低于 1 µs
的 748 对中 559 对波动超过 8%（74.7%），至少 100 µs 的 2,405 对中有 440 对（18.3%）。
[计时器](../benchmark/common/benchmark_common.h)测一批调用再取平均，CSV 保留六位小数毫秒。
对一次仅 16 ns 的调用，20 次合计约 320 ns，CSV 末位 1 ns 相当于单次耗时的 6.25%。
这是记录精度，无法据此推断系统时钟分辨率。

### 哪些热点先查

下表相对正式基线。百分比为每对 B/A 的中位数减 1，绝对差为每对 B−A 的中位数。
“M5 同程序波动”取 A、B 两侧各自三组波动率中位数中的较大值。它描述典型波动，不代表置信区间。
原始数据见 [M5 六轮](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/apple-m5/six.csv)、
[对上轮产品](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/apple-m5/direct.csv)、
[Xeon 三轮](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/linux-x86-64/cases.csv)。

| 平台与用例 | 超限 | 耗时变化 | 单次增加 | M5 同程序波动 | 建议 |
| --- | ---: | ---: | ---: | ---: | --- |
| M5 全零 U8 1080p C1 findNonZero | 6/6 | +9.63% | 6.328 µs | 0.21% | 优先隔离全零扫描。最差一对同程序波动仍达 12.96% |
| Xeon U8 1080p C3 reshape | 3/3 | +47.15% | 58 ns | — | 同型号上版也有 3/3，补长批次及逆序 |
| Xeon F32 1080p C1 reshape | 3/3 | +45.60% | 57 ns | — | 同尺寸 U8 C1 为 0/3，保留为对照 |
| M5 U8 640×480 C3 mean 默认线程 | 5/6 | +10.81% | 1.863 µs | 5.52% | 对上轮产品 0/3，先定位何时引入 |
| M5 U8 32×32 C1 convertScaleAbs | 5/6 | +25.92% | 139.5 ns | 20.54% | 延长采样，分离目标检查与内核耗时 |
| M5 F32 640×480 C1 释放再创建 | 5/6 | +11.61% | 14.5 ns | 16.80% | 分开统计分配与原尺寸复用 |
| M5 U8 1080p C3 交替形状创建 | 4/6 | +13.59% | 16 ns | 18.75% | 对上轮产品 0/3，暂不能归因于最近提交 |

同一 M5 Pipeline 程序[主测](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/apple-m5/pipeline.en.md)
与[补测](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/apple-m5/pipeline-repeat/pipeline.en.md)
分别有 121/144、48/144 行 CV 超限。单项通过数从 0 变为 3，保留两组结果。运行顺序、系统状态和
缓存都可能影响测量，现有证据不足以确定单一原因。

## 3. 先堵住能错误放行的路径

下列问题在 `07da51c` 上由最小输入复现。G1 已在[报告器](../benchmark/common/benchmark_report.py)
增加独立的数据校验，精确计算只用于对照。硬件和计时校准仍需 G2 验证。

| 输入或情形 | 原内部比较器 | 验收目标 |
| --- | --- | --- |
| 中位数为零、空值或 NaN | 单行实验中退出 0，回退记为 0 | 标记计时无效，不计算比值，阻断放行并补测。实际 M5 六轮 `IS_CONTOUR_CONVEX` 有三对含零值 |
| 两侧全部被状态过滤 | 可以比较 0 行、退出 0 | 过滤前校验冻结的全量键、状态与支持范围。空集、重复、丢项或未审核的新增项均要显式报错 |
| 相同键，线程 1 对 2，或采样配置不同 | 线程变化在单行实验中退出 0 | 先核对构建、CPU、输入、线程、预热、迭代、重复数、顺序与程序摘要，配置不一致的结果不能直接比较 |
| 校验和不同或缺失 | 只改变校验和仍退出 0 | 同版本跨轮漂移直接阻断。跨版本变化须关联精确键、前后校验和、提交及上游差分依据。不能仅按数量放行 |
| CSV 中恰好慢 8% | 50→54 ns 通过，75→81 ns 超限 | 对正数用十进制原值交叉相乘，`100 × B > 108 × A`。数学上两者均等于边界。历史结果继续按原公式重放 |

特别注意三点。

- 对 [M5 第二轮](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/apple-m5/internal/core_mat_s2_current.csv)
  的 U8 32×32 C1 VCONCAT，按精确小数演算该轮总数从 44 变为 43。旧结果仍是 44。
  精确算法标为 `exact.version=1`。计时为零和结果校验和为零含义不同，布尔结果为 false 时校验和可以合法为 0。
- 当前候选与上轮产品的校验和一致。对 `5aded64` 的既有变化包括 6 项双平面颜色转换、4 项 resize，
  Linux 另有 2 项 GEMM。逐键复核这些变化。调度改变另列，预期的优化路径切换仍需实际调度证据，
  没有 ISA 观测就记为未知。内部 CSV 不能独自证明运行了某种 ISA。
- [采集脚本](../scripts/measure_candidate.sh)现在先核对本次报告与元数据，再区分退出码 1 和采集错误。
  完整测量与 `--internal-only` 都记录四个程序的 SHA-256，复测后校验并随[工作流](../.github/workflows/ci-compare-on-demand.yml)
  上传。已有 Linux 完整归档缺这一项，不倒填。

### G1 回放验收

[自动化测试](../test/ci/test_benchmark_report.py)逐份核对比较数、超限数、增删项、前 20 项和加速比。
72 份中，70 份原先超限。其余 2 份仍有待核对的校验和变化，不能仅凭耗时放行。
累计 33,120 对，剔除 9 对含零耗时的计时后有 33,111 对可计算比值。旧公式累计超限 3,175 次，
精确算法为 3,172 次。下列三项均来自 M5 主测、U8 32×32 C1，均恰好慢 8%。

| 候选 | 轮次 | 用例 | A → B | 原判定 | 精确判定 |
| --- | --- | --- | --- | --- | --- |
| `4e86ab1` | 3 | MAT_CLONE full_copy | 75 → 81 ns | 超限 | 等于门槛 |
| `57a4df8` | 3 | MIN_MAX_IDX first_tie_threads_1 | 125 → 135 ns | 超限 | 等于门槛 |
| `742cfe4` | 2 | VCONCAT two_equal_inputs | 75 → 81 ns | 超限 | 等于门槛 |

累计 384 对校验和变化、54 对调度变化，均按轮次重复计数。同侧各轮的键、校验和与路径一致。
完整命令与退出码见[基准说明](../benchmark/readme.md#internal-report-validation)。
这些数字只用于核对报告器，不能替代新的性能测量或上游正确性证据。

## 4. 固定复测方法和退出条件

### 每次测量前

1. 固定原始基线 `5aded64`，另加最近一次产品提交作直接对照。下一轮产品基线为 `742cfe4`。
   原始基线发现累计损失，直接对照检查最近改动。不能通过逐轮移动基线消掉累计回退。
2. 冻结完整用例清单、专项约束和重点列表。重点至少包含本次改动触及的路径、前次未解释的回退、
   已接受快路径及其回退对照。每条记录包含平台、CPU、完整用例键、输入和分配模式。其余用例仍全量执行。
3. 先编译两侧所有程序，再开始计时。复用未变的 Release 程序，核对摘要，在同一机器交替运行。
   M5 记录供电、负载、空闲率与热警告，Linux 记录 CPU 型号、运行机、可用核心及配额。
   共享运行机用于发现问题。需要归因时在同一运行机完成复测，不能拼接两台机器各自的绝对时间。

### 先三轮，再按预定条件补一次

- 首轮固定 AB、BA、AB。每一对仍逐项执行 8% 比较。若某项超限、计时无效或重点项波动明显，
  复用相同程序补 BA、AB、BA，完整保存两组结果。三轮和六轮不能相加算九轮。
  复测用完仍无法解释的项保持未决，禁止重复运行直到出现通过结果。
- 对零计时和短调用，原组保留。增加独立的长批次诊断。建议先用不参与结论的预跑，
  以较快一侧估算使每个样本至少持续 1 ms 的迭代数，两侧取同一个向上取整后的值，
  冻结后分别预热、采 15 个样本，正反序各三对。达不到目标则继续标记无效。
  对 16 ns 的操作约需 62,500 次，避免给全部 920 项统一放大迭代数。
  保存原始批次总时间和调用次数，检查纯函数循环是否被编译器消除并保留计时外校验。
  [内部 runner](../benchmark/internal/run_header_regression.sh) 的 `micro` 目前映射到 `quick`，
  只换 profile 无法完成这种诊断。不同采样参数的结果不得混入原组。
- 给同一版本增加相同二进制对照，统计 A/A 和 B/B 的自然波动。历史数据可按第 2 节相邻配对估算。
  先将六轮中至少五次超限、且同程序典型波动不高于 4% 的项优先送入代码排查。
  **5/6 与 4% 仅用于确定排查顺序**。4% 取 8% 的一半作试验值，尚未经独立校准。
  其余重复超限先改进测量，单次大幅退化、关键路径或功能异常可直接升级，不等待五次。
  不用六个样本推断显著性，也不把高波动直接归为环境问题。

### 如何降低整套测量反复失败的概率

目前先跑完一侧的整个套件，再跑另一侧。即使顺序交替，同一用例的两次计时之间仍可能隔着数百个其他用例。
建议先在现有 runner 旁路试验以下流程。新旧流程都保留全量结果，避免只重跑失败项再拼出通过的报告。

1. **先测相同程序。** 在指定测量机上，用同一可执行文件同时充当 A 和 B，验证输入、计时和机器状态。
   对照本身触发 8% 时，记录具体项并排查环境或计时器。该批结果只做诊断，不据此放行候选。
2. **缩短配对间隔。** 在现有套件增加按完整用例键选取的能力。按冻结顺序分组交替执行，
   在进程外切换 A 和 B。两侧组内次序、预热、缓存策略和输入一致。验证分组前后输入指纹和校验和一致，
   尤其防止跳过早期用例后随机种子序列改变。每轮汇总仍须覆盖全部键，不能删掉困难用例。
3. **验证新方法能识别已知回退。** 用同机同程序比较新旧方案的波动分布、无效项数和总耗时。
   再加入一个已知回退和一个已修复的对照。现有 M5 1080p U8 C1 默认线程行平方和相对
   `5aded64`，在 `898c8e0` 为 6/6 超限，到 `742cfe4` 为 0/6。
   如果新方案检不出前者，或相同程序对照仍不稳定，就保留旧流程并继续诊断。
   新测量协议评审通过后再从头执行正式全量比较，历史与新协议分栏报告。

### 结果必须能够决定下一步

| 观测 | 下一步 | 放行规则 |
| --- | --- | --- |
| 正确性失败、结果变化无依据 | 先复现并修复，核对上游差分 | 阻断 |
| 证据缺失、计时无效、配置不匹配 | 修采集，保存原记录，按新批次复测 | 阻断，不能写成零回退 |
| 存在任何原门槛超限 | 保留失败，按重复性、每次增加耗时与实际调用次数分配排查优先级 | 原门槛仍失败，任何未解释重点回退都阻断发布 |
| 没有超限，证据有效，所有适用专项通过 | 在相同提交重放摘要、上游和集成验证 | 仅可进入发布清单复核，发布需另行授权 |

建议将“采集完成”“数据有效”“内部逐轮结果”“发布检查”分列显示。每项记录保留原始文件、
提交、主机、用例键、耗时、比值、校验和、路径、失败原因、复现记录及处理结论。
CI 先上传完整产物，再由独立步骤检查。任何失败和无效证据都要展示，不能被汇总状态遮挡。
排查单可通过单变量修复与全量复验关闭。若怀疑测量问题，须有同程序复现、测量修复和同配置重测三类证据。
旧记录不修改，任何豁免或准入规则调整都需单独评审。

### G2 在 M5 上的初步验证

[双平台对照](../benchmark/opencv_compare/results/2026-12-17-p8-gate/README.md)中，
M5 原始基线与自身比较，有 16 项连续三轮超限，全部集中在 640×480 输入。
上轮产品与自身比较只有 1 项三轮超限。两组没有交集。按任意方向超过 8% 统计，
短于 1 µs 的 750 对中有 333 对，双方都不少于 100 µs 的 2,466 对中有 698 对。
短调用校准只能解决一部分测量问题。[G2c](cvh-p8-g2c.md) 给出了缩短计时间隔的实验结果。

在 4,096 点轮廓上，`isContourConvex` 检查前两次转向就能返回 false。
单独测这个输入，20 次调用一批时 180 个样本有 44 个为零。按首次预跑推算的
496,630 次仍不足 1 ms，保留为无效。另一次固定 1,048,576 次的诊断，180 个样本全部超过 1 ms。
因此应在校准时实测批次下限，再冻结双方共用的调用次数。计时应保留批次总纳秒和次数。
每次调用约 1.1 ns，即使批次够长，每次耗时四舍五入到整数纳秒仍可能掩盖差异。

## 5. 实施顺序与原始验收条件

| 顺序 | 具体改动或对照实验 | 验收 |
| --- | --- | --- |
| 1　报告器 | 在现有报告器补数据校验、精确边界与两层结果。测试覆盖第 3 节及 7.99%、8.00%、8.01% | 旧判定可回放，新旧差异逐项列出，不能出现零行成功 |
| 2　测量 | 固定清单、程序摘要、换序和短调用校准。先离线试跑，再让 CI 单独展示 | 同版本 A/A 与 B/B、已知慢版本和修复版本均有对照。用独立数据评估误报、漏报与耗时，再决定是否启用 |
| 3　M5 全零扫描 | [find_nonzero_rows](../include/cvh/core/detail/reduce_ui.hpp) 全零路径逐向量判断。试验合并相邻块检测，保留非零块的原行序和尾部 | [专项](../test/core/internal/reduction_nonzero_dispatch_test.cpp)覆盖全零、稀疏尾、密集、ROI、未对齐与强制回退。逐点对照上游，不能只依赖首尾点摘要 |
| 4　Xeon 视图 | [计时循环](../benchmark/core_mat_header_benchmark.cpp)包含按值传入尺寸向量、[临时 Mat 头与赋值](../include/cvh/core/detail/mat_impl.hpp)。分别比较向量和指针重载、构造与赋值，统计尺寸存储分配 | 两项热点与 U8 C1 对照同测。[reshape 测试](../test/core/mat/reshape_test.cpp)保留共享存储、异常、ROI 和引用计数，不改变公开接口 |
| 5　M5 小图与创建 | [U8 convertScaleAbs](../include/cvh/core/detail/math_impl.hpp) 当前走标量，先隔离 `prepare_dst` 里两次 `shape()` 与实际计算。Mat 分开测复用、交替、释放再创建 | [数学专项](../test/core/internal/math_dispatch_test.cpp)保留舍入、饱和和别名检查。创建路径保留 ROI 清理及自定义分配器语义。mean、EPYC patchNaNs 继续跟踪 |

上表记录原始假设。[第 13 节](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)记录实测与回退。
每次只改一个变量，先专项再模块，随后运行优化开关、上游、
消毒器、头文件与双平台正式复验。若出现可复现的新增回退，记录数值与原因并撤回失败方案。

## 附录　复核第 2 节

在仓库根目录运行下列只读示例。使用 Python 3 和现有报告器读取已归档的原始 CSV，
核对逐轮超限数，按原浮点公式回放，不修改历史结果。相邻波动另按 CSV 精度转换为整数纳秒再比较。
脚本中的 `repeat-low` 与 `repeat-high` 分别表示重复超限中典型波动不高于或高于 4% 的用例。
`742cfe4` 的 M5 归档应输出 613、302、1、3、1 项，依次对应零次超限、一至四次、重复低波动、重复高波动和无效。

<details>
<summary>展开归档复核命令</summary>

```bash
python3 -B - <<'PY'
import json, sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median
sys.path.insert(0, "benchmark/common")
import benchmark_report as br

def read(path, suite):
    raw = br.read_csv(path)
    ok = [r for r in raw if r["implementation"] == "cvh_headers" and r["status"] == "OK"]
    rows = {br.row_key(r): r for r in ok}
    excluded = [r["variant"] for r in raw if r["status"] != "OK"]
    assert excluded == ([] if suite == "core_mat" else ["INTER_CUBIC_OUTSIDE_ACCEPTED_CONTRACT"])
    assert len(rows) == len(ok) == {"core_mat": 716, "imgproc": 204}[suite]
    assert all((r["suite"], r["warmup"], r["iters"], r["repeats"], r["threads"]) ==
               (suite, "2", "20", "5", "1") and r["checksum"] and r["dispatch_path"] for r in ok)
    return rows

def pairs(block):
    for suffix in ("", "_s2", "_s3"):
        sides = [{}, {}]
        for suite in ("core_mat", "imgproc"):
            name = suite + suffix
            a, b = [read(block / f"{name}_{s}.csv", suite) for s in ("baseline", "current")]
            assert a.keys() == b.keys()
            meta = json.loads((block / f"{name}_summary.json").read_text())
            assert meta["missing"] == meta["added"] == 0 and meta["max_slowdown"] == 0.08
            n = sum(hit(br.row_metric_ms(a[k]), br.row_metric_ms(b[k])) for k in a)
            assert n == meta["failures"] and len(a) == meta["compared"]
            sides[0].update(a)
            sides[1].update(b)
        yield sides

def hit(a, b):
    return a > 0 and b > 0 and b / a - 1.0 > 0.08

for tag in ("f32", "rows", "squares", "arm64"):
    root = Path("benchmark/opencv_compare/results") / f"2026-12-15-p8-{tag}"
    m = root / "apple-m5"
    hashes = [set((p / "binaries.sha256").read_text().splitlines()) for p in (m, m / "extra")]
    assert len(hashes[0] & hashes[1]) == 4
    runs = [*pairs(m / "internal"), *pairs(m / "extra/reverse-order")]
    linux = list(pairs(root / "linux-x86-64/internal"))
    for block in (runs, linux):
        assert all(x.keys() == block[0][0].keys() for x,y in block)
        print(tag, "M5" if block is runs else "Linux",
              [sum(hit(br.row_metric_ms(x[k]), br.row_metric_ms(y[k])) for k in x) for x,y in block])
    counts, spread, total = Counter(), 0, 0
    bands = Counter()
    for k in runs[0][0]:
        times = [[br.row_metric_ms(s[k]) for s in run] for run in runs]
        gaps = []
        for j in (0, 1):
            assert len({(r[j][k]["checksum"], r[j][k]["dispatch_path"]) for r in runs}) == 1
            ns = [int(Decimal(r[j][k]["median_ms"]) * 1000000) for r in runs]
            q = []
            for x,y in zip(ns[::2], ns[1::2]):
                if min(x,y) <= 0:
                    continue
                q.append(max(x,y) / min(x,y))
                band = "<1us" if min(x,y) < 1000 else ">=100us" if min(x,y) >= 100000 else "mid"
                bands[band, "all"] += 1
                bands[band, "spread"] += q[-1] > 1.08
            spread += sum(z > 1.08 for z in q)
            total += len(q)
            if len(q) == 3:
                gaps.append(median(q))
        if len(gaps) < 2:
            counts["invalid"] += 1
            continue
        hits = sum(hit(a, b) for a,b in times)
        label = ("zero-hits" if not hits else "1-4" if hits < 5 else
                 "repeat-low" if max(gaps) <= 1.04 else "repeat-high")
        counts[label] += 1
        if tag == "arm64" and hits >= 5:
            print(br.short_case(runs[0][0][k]), hits, round(100*(max(gaps)-1), 2),
                  round(100*(median(b/a for a,b in times)-1), 2),
                  round(median(b-a for a,b in times)*1e6, 1))
    print(tag, spread, total, dict(counts))
    if tag == "arm64":
        print(dict(bands))
PY
```

</details>
