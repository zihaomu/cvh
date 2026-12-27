# `benchmark` Framework

内部回归比较不同版本的 cvh，OpenCV 对比衡量相同输入下两套实现的差距。
Core 和 Imgproc 按算子计时，Pipeline 另测整条模型输入链。

## Mode A: Internal Header-only Regression

内部回归模式回答的问题是：这次改动让 `cvh` 自己变快了，还是变慢了？

约束：

- 只比较 header-only 产物，不依赖 OpenCV，不依赖需要编译的 `.cpp` 扩展层。
- baseline 和 candidate 必须使用同一组 case、同一套输入生成规则、同一套编译参数和同一台机器。
- baseline 可以来自旧 commit、上一版发布产物、或同一二进制内强制 scalar fallback 的诊断行。
- 比较版本时，两边共用当前的基准源码和 CMake 配置，分别编译对应版本的 `cvh::headers`。
- 结果用于本项目优化决策，可以作为 CI gate。

每次运行在构建目录旁创建独立的结果目录。`meta.json` 记录版本、二进制摘要和
配对顺序。每个模块保留每轮原始 CSV、汇总 JSON 和 Markdown。两套测试都执行完再
返回最终状态，已有报告保留在原目录。

推荐实现名：

| Implementation | 含义 |
|---|---|
| `cvh_headers` | 各自 commit 的唯一公开计算 target；报告通过 baseline/current 输入区分版本。 |
| `scalar_fallback` | 同一二进制内强制 fallback 的诊断路径，只用于拆内核成本。 |
| `opencv_ui_fastpath` | 同一二进制内直接 OpenCV UI fast path 的诊断路径。 |

当前 canonical 纯 header-only benchmark：

| Target | Scope | 状态 |
|---|---|---|
| `cvh_benchmark_core_mat_header` | `Mat` 生命周期、布局、复制、转换、基础计算、random 和点变换。 | Mode A `core_mat` 聚合 target。 |
| `cvh_benchmark_imgproc_header` | 已接入聚合矩阵的 imgproc 公共 API，含区域/轮廓、形状、直方图和模板匹配。 | Mode A `imgproc` 聚合 target。 |
| `cvh_benchmark_pipeline_header` | prepared staged 与 packed/YUV F32/U8/S8、resize/letterbox fused 模型输入链；记录 execution group、完整中间图、workspace 和实际 route。 | Mode A `pipeline` canonical target。 |

当前专项诊断 benchmark：

| Target | Scope | 状态 |
|---|---|---|
| `cvh_benchmark_cvtcolor_bgr2gray_header` | `CV_8UC3` `BGR2GRAY` / `RGB2GRAY`，含 scalar/public/direct UI/micro rows。 | 可用于 imgproc 内部诊断。 |
| `cvh_benchmark_resize_bilinear_header` | `CV_8UC1` `INTER_LINEAR` exact 2x downsample，含 scalar/public/direct UI/micro rows。 | 可用于 imgproc 内部诊断。 |

最小运行示例：

```bash
cmake -S . -B build-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DCVH_BUILD_TESTS=OFF \
  -DCVH_BUILD_BENCHMARKS=ON

cmake --build build-bench --parallel 2 --target \
  cvh_benchmark_core_mat_header \
  cvh_benchmark_imgproc_header \
  cvh_benchmark_cvtcolor_bgr2gray_header \
  cvh_benchmark_resize_bilinear_header \
  cvh_benchmark_pipeline_header

mkdir -p benchmark/results/internal/imgproc/quick

./build-bench/cvh_benchmark_cvtcolor_bgr2gray_header \
  --profile quick \
  --warmup 3 \
  --iters 10 \
  --repeats 7 \
  --output benchmark/results/internal/imgproc/quick/cvtcolor_current.csv

./build-bench/cvh_benchmark_resize_bilinear_header \
  --profile quick \
  --warmup 3 \
  --iters 10 \
  --repeats 7 \
  --output benchmark/results/internal/imgproc/quick/resize_current.csv

./build-bench/cvh_benchmark_imgproc_header \
  --profile quick --warmup 1 --iters 3 --repeats 3 \
  --output benchmark/results/internal/imgproc/quick/imgproc_header_current.csv

./build-bench/cvh_benchmark_pipeline_header \
  --profile stable --warmup 3 --iters 3 --repeats 7 \
  --output benchmark/results/internal/pipeline/stable/current.csv
```

Pipeline target 在同一二进制、同一输入和单线程下比较 `staged_p0` 与 `fused_p1`。
它先逐 byte 验证输出，再采样 prepared `run()`；CSV 不从平台推断执行路径，而是记录
`PipelineRunInfo` 的 actual/observed route，并同时记录 execution groups、完整中间图和
workspace。指定 `--output` 时会同步生成 `<output>.meta.json`。

Core 逐元素算子还支持在同一二进制内强制 scalar，用于排除编译器和机器差异：

```bash
cmake --build build-bench --parallel 2 --target cvh_benchmark_core_mat_header

./build-bench/cvh_benchmark_core_mat_header \
  --profile quick --dispatch scalar --threads 1 \
  --output benchmark/results/internal/core_mat/quick/scalar.csv

./build-bench/cvh_benchmark_core_mat_header \
  --profile quick --dispatch auto --threads 1 \
  --output benchmark/results/internal/core_mat/quick/auto.csv
```

`dispatch_path` 记录实际分派结果。Auto 允许特化内核、通用向量路径和标量回退。
核对报告中的 ISA 字段时，保留无法识别的结果。

分析 GEMM 耗时可以单独运行 square/skinny/wide 矩阵和
end-to-end/pack-only/pack-once/kernel-only 组件：

```bash
./build-bench/cvh_benchmark_core_mat_header \
  --profile quick --ops GEMM --dispatch auto --threads 1 \
  --warmup 2 --iters 100 --repeats 3
```

`cvh_benchmark_imgproc_header` 在 640x480 anchor 上记录 pyramid 的
`public_reuse`、`public_recreate`、`precompute` 和
`precomputed_workspace` kernel 行。两者都会显式把 `cvh` 线程数设置为
CSV 中记录的线程数，不能仅依赖 OpenMP 环境变量。

`core_mat` 的逐元素矩阵同时包含 Mat-Mat、Mat-Scalar/Scalar-Mat、`inRange` 的
Mat/Scalar bounds，以及 masked Mat-Mat/Mat-Scalar bitwise 变体；这些 variant 使用相同
输入分别运行 `--dispatch scalar` 和 `--dispatch auto`，用于独立判断 broadcast、
compare/reduce 和 mask/select 的收益。

F32 数学 case 包含 `EXP`、`LOG`、`POW(power=1.75)`、`POW(power=3)` 和
`PATCH_NANS`。它们同样支持 `--dispatch scalar|auto`；通用幂与整数幂分开记录，避免
`exp(log(x) * power)` 的成本掩盖整数 exponentiation-by-squaring fast-path。

### 配对验收

先用同一可执行文件做 A/A 对照，再指定基线对比两个版本。以下命令在仓库根目录运行。

```bash
benchmark/internal/run_header_regression.sh --control --suite all --profile stable --pairs 3
benchmark/internal/run_header_regression.sh --baseline-ref b909b5c --suite all --profile stable
```

- `stable` 要求 Release 构建。默认单线程，预热 2 次，每批 20 次，采样 5 批，按 AB、BA 交替执行六对。
  A 始终是基线。对可能在前几次迭代就退出的 `IS_CONTOUR_CONVEX`，每批至少
  4,096 次调用，以 CSV 中的实际次数为准。旧批量的记录仍可单独重放。
- 先核对冻结清单、输入尺寸、采样参数、校验和及各版本内部的路径一致性。
  允许两个版本间有记录的路径变化。缺项、中位耗时为零或校验和变化都使证据无效。
- 每轮用候选耗时中位数除以基线耗时中位数。对 CSV 的十进制数做精确比值比较，
  等于 1.08 通过。只要一对超限就保留失败。至少三对且每对都超限时，报告会标记
  `repeated`，优先复核。A/A 也超限时先查负载、计时和二进制布局。
- `0` 表示逐对通过，`1` 表示存在超限，`2` 表示证据无效。先处理无效记录，
  再分析有效记录里的超限分布。任何一次失败都不能被整套几何均值抵消。
- 重放已有 CSV 时，向 `python3 benchmark/common/benchmark_report.py internal
  --suite imgproc --stable` 逐对追加 `--baseline A.csv --current B.csv`，并指定
  `--output-json` 和 `--output-md`。`--control` 只用于同一二进制的两组实测。
  [P11 原始数据](opencv_compare/results/2026-12-25-p11-regressions/README.md)
  也由 `python3 -B benchmark/common/test_benchmark_report.py` 在 CI 重放。

### 超限原因复核

使用 [attribution.py](internal/attribution.py) 在同一台机器上交替测量 A（基线）、B（候选）和 C（重新运行 A）。
六轮覆盖全部六种顺序。两侧都用现有的 Release 构建、同一套输入和编译配置。
`internal` 表示 Imgproc，`core_mat` 表示 Core，`full` 表示单线程 OpenCV 全量对比。
Linux 可用 `--cpu N` 固定到指定核心。省略时沿用系统调度。使用新的工作目录和报告路径。

```bash
python3 -B benchmark/internal/attribution.py --driver internal \
  --builds build-perf-baseline build-perf-candidate \
  --work build-perf-paired/abc --output build-perf-paired/abc.json
```

- `failures` 和 `candidate_exit` 单独保留 B/A 的逐对判定。每个有效用例的
  `failed_pairs` 列出超过 1.08 的轮次，等于 1.08 通过。报告命令对候选、对照或布局
  中任何一次正向超限返回 1，输入无效返回 2，全部通过返回 0。诊断不能覆盖稳定验收。
- 采集器记录可执行文件与 CSV 的 SHA-256，检查完整表头、独立样本和运行顺序。
  每次运行都要有带时区的 `utc`、`finish`。开始必须早于结束，相邻进程不能重叠。
- `control_scatter` 标出同一二进制两次耗时的较大值超过较小值 1.08 倍的轮次。
  `unstable_control_pairs` 表示整轮 C/A 的用例比值中位数超过 1.08。
  新采集的 `pairs[].usage` 记录进程实际耗时、CPU 时间和非自愿上下文切换数。
  如果发生切换且实际耗时超过 CPU 时间的 1.08 倍，标出 `off_cpu`。旧数据无此记录时为 `null`。
  `machine_overlap` 记录该用例超限且同轮出现整轮对照超限或任一进程 `off_cpu` 的轮次。
  负载均值、I/O 等待和调度都会影响判断，不能据此确定某次调用变慢的原因或扣减耗时。
- 追加 `--layout` 时，`layout_sensitive` 要求同一版本的两种布局之间，
  较慢布局六轮的最小值仍超过较快布局六轮最大值的 1.08 倍。
  `operator_candidate` 要求 B/A 六对、四种布局共 24 对全部超限，
  所有候选布局的中位数与所有基线布局的中位数之比均超过 1.08，
  且没有该用例的对照波动或 `machine_overlap`。它用于确定调查优先级，仍需单算子验证。
  两种信号可以同时出现。没有布局数据时两项为 `null`。

重放[已归档的 EPYC 数据](opencv_compare/results/2026-12-26-p11-f32-swap-isolation/README.md)
时，将 `epyc-9334/full.zip` 与 `epyc-9334/layout.zip` 解压到同一空目录。
下面的命令会保留 108 次候选超限、71 次对照超限和 301 次布局超限，返回 1。

```bash
python3 -B benchmark/internal/attribution.py --driver full \
  --runs "$work/full" --layout "$work/raw" --output "$work/diagnosis.json"
```

单独执行 `gcc_layout.py` 仍要求跨版本路径相同。联合复核要求两版零填充文件摘要、
CPU、采样和用例与各自独立测量一致。每个版本内检查全部分派，跨版本变化写入
`changed_route` 和两侧路径字段。内部比较还要求逐用例校验和一致。
原始全量驱动不导出逐项校验和，结果只用于诊断。

### 确认布局干扰后的验收

**把是否继续改算子和是否允许发布分开记录。** 先冻结默认 Release 的基线和候选，
在同一台机器、固定核心和线程数下保存完整的六轮 A/B/C 与四种链接布局。
原始逐对门槛始终为 8%。不得调整布局取最快的一组，或把受影响用例移出分母。

1. **筛选。** 仅复核原始 B/A 配对中位数超过 1.08、`layout_sensitive` 为真、运行路径一致的用例。
   若超限与机器波动重合，先独立重测并保留原记录。若四种布局均支持 `persistent_loss`，
   继续检查实现。两种情况均不标记布局复现。
2. **核对二进制。** 用反汇编确认调用点、实际热函数及归一化指令。分别固定每个版本的
   其他符号，仅移动热函数。先跑原始隔离版，再将两版放到四个相同地址。
   按[地址实验](opencv_compare/results/2026-12-26-p11-call-checks/epyc.md#verification-and-reproduction)
   的顺序，取套件 A、B 和隔离 A、B 的入口分别加 4096 字节，前两个地址记作 X、Y。
   每组各跑六轮 A/B/C，保留全部 90 份单用例 CSV。评审人对照归档校验源码、编译器、
   指令和符号清单。重放程序只能核对清单间的一致性和 CSV，无法从摘要还原二进制。
3. **交叉验证。** 原始隔离版和四个同址组的 B/A、C/A 均不得正向超限。参与交叉比较的
   X、Y 两组还须逐对满足双向 1.08 倍限制。按轮计算 B(Y)/A(X)、A(Y)/A(X)、B(Y)/B(X)，
   三组中位数都要超过 1.08，反向 B(X)/A(Y) 的中位数要小于 1/1.08。
   交叉比较重用原始样本，不能将其计作独立轮次。
4. **处理。** `placement_review.placement_reproduced=true` 表示在本次构建中复现了布局影响。
   将该用例转交构建和布局复核，停止为它增加算子分支。其他用例继续逐项调查。
   证据不足时保留未决状态，同址仍慢时优先检查独立算子和对照。源码、工具链、布局、
   设备或采样改变后，重新采集。只有最终默认构建通过完整验收才可解除性能阻塞。

下面从仓库根目录重放 [P11.3J](opencv_compare/results/2026-12-26-p11-call-checks/epyc.md)。
`--placement` 只接受带 `--layout` 的 Imgproc `internal` 重放，目标须有原始候选超限。
同一组隔离与同址实验的最小值和中位数必须为正、次序正确且不能成对重复。
无效证据返回 2，不生成报告。有效复核仅追加 `placement_review`，退出码仍为 1。

```bash
work=$(mktemp -d)
src=benchmark/opencv_compare/results/2026-12-26-p11-call-checks
for part in internal layout page; do
  unzip -q "$src/epyc-$part.zip" -d "$work"
done
python3 -B benchmark/internal/attribution.py --driver internal --runs "$work/internal" \
  --layout "$work/raw" --placement "$work/page" --output "$work/review.json"
```

稀疏 ConnectedComponents 同址 0/24 超限，恢复原始页内偏移后中位数为 1.087 倍，
交换后为 0.912 倍。参与交叉比较的两个地址没有对照超限。原始套件第 3 轮的对照超限、
另两个地址的反向波动以及全套件的 48 次候选、41 次对照、183 次布局超限都保留。

### 性能优化的合入裁决

对声称有优化收益的 PR，使用 [merge_review.py](internal/merge_review.py) 分别复核
M5 和 EPYC 的 Imgproc 稳定套件。它从原始 CSV 重算，保留 `original`、`repeat`
和所有布局超限。**机器诊断与最终合入决定分开记录。**
发布验收继续执行原来的逐对 8% 规则。一般 PR 的 CI 要求保持不变。

**先确定范围。** 在 PR 中列出基线、候选提交或补丁摘要、工具链、主机、所有受影响的
`OP/VARIANT` 和验证方式。每个目标覆盖全部尺寸，多个目标重复传 `--target`。
Imgproc 的 `note` 也会记录内核路径。同一侧各轮、布局和复测的记录必须一致。
跨侧的 `dispatch_path` 或 `note` 变化都需要声明，工具保留两侧原文供人工核对。
受影响路径未列入稳定套件时，另附相应的全量或独立复测及正确性结果。比如稳定套件中
只有加权累加，不能据此放行其余三项。按变更范围核查目标，禁止事后挑选最快的子集。

**再采集两组。** 每台主机按[超限原因复核](#超限原因复核)先后独立采集两组六轮 A/B/C。
复测须使用完全相同的可执行文件、CPU 设置、输入、采样和校验和。若使用 `auto`，
评审人核对实际主机。每组保留全部进程，不得挑选轮次或用新结果覆盖历史失败。
各组错开运行。旧布局日志只有秒级开始时间，工具检查从首次到末次开始之间的
已知区间，最后一个进程是否与其他测量重叠还需人工核对。

```bash
python3 -B benchmark/internal/merge_review.py \
  --runs "$first" --repeat "$second" --target CVTCOLOR/BGR2RGB_F32 \
  --layout "$work/raw" --placement "$work/page" --output "$work/review.json"
```

没有布局实验时省略最后两个证据参数。每个 `--placement` 只覆盖一个完整用例，
多个用例分别提交。工具按下表从上往下诊断，整份报告保留最严格的结果。
缺少必需数据、复用整轮计时、二进制或校验和错配等输入错误返回 2，不生成裁决。

| 结果 | 条件和处理 |
| --- | --- |
| `block` | 目标在任一组或任一布局有正向超限、存在未声明的路径变化，或四种布局显示持续损失。修改或撤回候选。 |
| `retest` | 任一用例的同二进制对照双向波动超过 8%、收益无法复现、机器波动与回退重合，或仍有未解释的超限。按报告中的用例和轮次补证。仅仅换布局后恢复，仍在此列。 |
| `manual_review` | 唯一剩余的问题是下述已确认的非目标布局影响。原始验收仍失败，须人工裁决。 |
| `clear` | 所有用例均无上述问题且目标收益复现。仅表示该主机的稳定套件复核完成。 |

`clear` 返回 0，其余有效裁决返回 1。原始 `candidate_exit`、`exit_code` 和
`failed_pairs` 独立保留。比值正好等于 1.08 不算超限。证明优化收益另看每个目标在
两组中 B/A 和 B/C 的配对中位数是否都小于 1。`target_ratios` 依次列出原组 B/A、B/C
和复测 B/A、B/C。`worst_ratio` 是该用例两组默认链接的最坏 B/A。
用例均值和其他目标的收益不能抵消单次超限。

**产品合入复核。** 工具输出是对两组原始实验的诊断。`reason` 只列优先级最高的一项，
复核时要检查所有轮次和布局。`retest` 必须附针对性复核记录。不能把 8% 提高到另一个数，
也不能用其他算子的收益抵销回退。

1. **先排除阻塞项。** 证据无效、正确性失败、未声明的路径改变、目标在稳定套件任一默认构建或布局超限、
   目标收益无法重复，或确认的算法回退，均不得通过例外合入。保留有价值的候选为草稿 PR。
   单独记录全量 OpenCV 对比的异常，核对相邻用例、参考库和重复实验。该驱动只用于诊断。
2. **区分对照和产品。** 标出每个用例两组各自的 B/A、B/C 中位数以及超过 1.08 的轮次。
   保留所有单次异常，列出两组都复现的用例。仅有 A/C 波动时检查反向对照或独立隔离实验。
   对照波动本身既不能证明产品变慢，也不能抹去候选超限。
3. **集中调查重复损失。** 沿用隔离实验的筛选方法。任一组六轮里至少三次超限的用例，
   以及两组均超限、跨尺寸同向或绝对开销大的用例，都要核对第二基线、布局及既有隔离数据。
   区分默认链接和人为填充，逐项保留每种布局的风险。未解释的可重复损失继续阻塞。
   仅有偶发超限时记录最坏值及其未复现证据，不能直接标记为机器噪声。
4. **核实布局影响。** 对归因为布局的用例执行[单函数同址和反向验证](#确认布局干扰后的验收)。
   工具的 `manual_review` 要求两组对照稳定、超限只发生在默认位置及其零填充副本，
   且各组中位数和最大值分别不超过还原组的对应值。超出这些范围时工具仍报 `retest`。
   独立评审另查实测与还原的差值、反向结果、地址、指令、其他位置及绝对成本。
   没有充分证据解释持续损失时维持阻塞。无需为了精确拟合一次测量而修改无关算子。

**签署与失效。** 保留机器判定与原始退出码，单独记录产品合入决定。
两台主机的复核、必需 CI、差分、校验和、受影响路径和独立复测都要有证据。
独立评审人核实目标范围、每项重复损失和待接受的实际风险。维护者或其明确授权的
审核流程逐项接受或拒绝，记录负责人及回退条件。任何未决的实质回退、证据缺口、
缺少授权或审核分歧都阻止合入。不得仅凭报告退出码自动合并。
批准只对本次产品变更及实测二进制生效，不得成为算子白名单或发布豁免。
产品、工具链、基准输入、二进制或目标范围改变时须重新验证。只改报告时要核对原始摘要。
PR 记录至少包括以下内容。

- 基线和候选版本，两个主机的报告 SHA-256、各自裁决、完整目标清单及附加验证。
- 每个例外的用例、超限轮次、最坏比值、同址及交换结果、证据链接和保留风险。
- 独立评审意见、维护者结论、日期、负责人和回退条件。

参见 [F32 通道交换与 Accumulate 两次实测](opencv_compare/results/2026-12-27-p11-merge-review/README.md)。

### GCC 链接布局对照

只有在单个改动使无关算子反复变慢时才追加此诊断。默认验收仍使用上面的
`run_header_regression.sh`。在 Linux x86-64 上用同一 GCC、Unix Makefiles、
标准 Release 参数和同一版测试程序准备两到三个已构建的可信 CMake 目录。
第一项是基线，后面每项只改待验证的头文件。使用同一份 OpenCV 构建运行
`full`。指定的 CPU 应在进程允许的亲和性范围内。

```bash
python3 -B benchmark/internal/gcc_layout.py --driver internal --cpu 24 \
  --builds build-perf-baseline build-perf-candidate \
  --work build-perf-paired/imgproc-layout --output build-perf-paired/imgproc-report
python3 -B benchmark/internal/gcc_layout.py --driver internal \
  --replay build-perf-paired/imgproc-layout/raw --output build-perf-paired/imgproc-replay
```

`internal` 对应 `cvh_benchmark_imgproc_header` 的 204 个有效用例，`full` 对应
`cvh_benchmark_opencv_compare` 的 369 个有效用例。两者各保留一项不支持的用例。
使用新目录以保留旧证据。脚本读取各目标的 `link.txt`，先逐字节复现原可执行文件，
再把填充放在同一批目标文件前。用 `nm` 检查指定符号的入口地址对 64 取余后
覆盖 0、16、32、48，且符号长度不变。若无法覆盖则停止。链接地址只记录位置，
执行路径和 ISA 取自基准程序的实际观测。

每种布局取六对样本。两版交替 AB、BA，三版轮换所有六种顺序。每轮改变布局顺序。
`layout.csv` 保留每个布局的原始超限数和各版本的耗时中位数。`layout.meta.json`
记录输入摘要和总计。`misses_by_layout` 的顺序与元数据中的 `pads` 一致，首项为原始链接。
对同一个用例，先在每个布局内取六轮中位数，再计算以下指标。

- `balanced_ratio` 是候选四个中位数的中位数除以基线四个中位数的中位数。
- `low`、`high` 为 16 种布局组合下候选与基线耗时比的最小值、最大值。
  `crosses_limit` 表示该范围跨过 1.08。布局和运行时噪声都可能造成这种现象。
- `persistent_loss` 要求 24 对全部超限且 `low > 1.08`。`consistent_gain`
  要求 24 对无超限且 `high < 0.92`。单次超限仍返回 1。无效或缺失的证据返回 2。
  全量对比中的 8% 检查仅用于诊断，诊断结果不能覆盖默认验收的失败。

## Mode B: OpenCV Upstream Compare

### 单算子对比

[比较脚本](opencv_compare/README.md)默认在同一台机器上用单线程对比
`cvh_auto` 与 OpenCV。不同模式共用 `cvh::headers`。

| 参数 | 报告中的实现 | 用途 |
| --- | --- | --- |
| `--impls auto` | `cvh_auto` | 正常产品分派，允许符合条件的特化内核 |
| `--impls ui` | `cvh_ui` | 强制 OpenCV Universal Intrinsics，排除直接 ISA 特化 |
| `--impls scalar` | `cvh_scalar` | 验证标量回退 |

`--impls auto,ui,scalar` 可在同一轮运行三种模式。用 `--ops PHASE2_P0`
单独检查 17 个操作族的 26 个用例。每次对比应记录两个项目的提交、构建配置、
CPU、线程和采样参数。默认输出位于 `benchmark/opencv_compare/results/`，
正式结果见[报告索引](opencv_compare/results/README.md)。

### Pipeline 完整链对比

```bash
cmake -S . -B build-pipeline-proof-opencv \
  -DCMAKE_BUILD_TYPE=Release \
  -DCVH_BUILD_TESTS=OFF \
  -DCVH_BUILD_BENCHMARKS=ON \
  -DCVH_ENABLE_OPENCV_COMPARE=ON \
  -DOpenCV_DIR=/path/to/opencv/build

cmake --build build-pipeline-proof-opencv \
  --target cvh_benchmark_pipeline_compare --parallel 2

prefix="benchmark/results/opencv/pipeline/stable/$(date -u +%Y-%m-%d-%H%M%S)"
mkdir -p "$(dirname "$prefix")"
for session in 1 2 3; do
  ./build-pipeline-proof-opencv/cvh_benchmark_pipeline_compare \
    --profile stable --cache-mode both --threads 1 --ring-mib 64 \
    --warmup 20 --iters 50 --repeats 15 --session "$session" \
    --output "$prefix-session-$session.csv" || break
done
```

`cvh_benchmark_pipeline_compare` 由 machine-readable
`pipeline_model_input_cases.csv` 驱动，比较 `cvh_staged`、
`cvh_fused_scalar`、`cvh_fused_auto` 和预分配的 `opencv_explicit` 完整模型输入链。
计时前会先用独立 scalar oracle 验证输出；OpenCV backend 只存在于该可选 target 的独立
translation unit，不进入 `cvh::headers`、安装包或默认 configure。它记录 hot/streaming、
实际 dispatch/ISA、完整中间图、显式临时内存和冻结误差。正式性能结论和采样门槛以
[Pipeline 性能验证计划](../doc/pipeline-performance-proof-plan.md)为准。

三个 session 均成功后，在同一个终端中聚合全部样本。

```bash
python3 -B scripts/report_pipeline_proof.py \
  --label "candidate label" \
  --output-csv "$prefix-aggregate.csv" \
  --output-md "$prefix-report.md" \
  "$prefix-session-1.csv" \
  "$prefix-session-2.csv" \
  "$prefix-session-3.csv"
```

reporter 要求至少三个不同 session id，遇到任何 correctness failure 会停止；输出包含
逐 predicate 几何平均、deterministic bootstrap 95% CI、3% CV 稳定性门禁、PF1–PF6
家族门禁和 L1 结构证据，并拒绝覆盖已有报告。

## Suites

### `core_mat`

第一优先级是 `Mat` 基础成本，而不是泛化数学库。

候选 case：

| Area | Case |
|---|---|
| Allocation/lifetime | `Mat::create`, `release`, reuse create, reallocation create。 |
| Copy/layout | `clone`, `copyTo`, continuous copy, ROI/non-contiguous copy。 |
| Fill/convert | `setTo`, `convertTo`, saturating cast。 |
| Shape/view | `reshape`, ROI construction, step/stride traversal。 |
| Basic array ops | `add`, `subtract`, `multiply`, `divide`, `compare`, `merge`, `split`，等这些进入 header-only contract 后再纳入 gate。 |

核心指标：

- `ns/op`：适合小矩阵和元数据操作。
- `MElems/s`：适合元素级算子。
- `GB/s`：适合内存带宽型路径。
- allocation count 或 reuse/recreate 标记：用于拆 `Mat::create` 影响。

目标 target：

```text
cvh_benchmark_core_mat_header
```

### `imgproc`

第一优先级是 AI vision 预处理/后处理中高频、容易被 OpenCV 用户感知的算子。

候选 case：

| Area | Case |
|---|---|
| Resize | `INTER_NEAREST`, `INTER_NEAREST_EXACT`, `INTER_LINEAR`，覆盖 downsample/upsample/非整数缩放/非对齐宽度。 |
| Color | BGR/RGB/GRAY/BGRA/RGBA，YUV encode/decode 家族按已支持布局覆盖。 |
| Threshold/LUT | `threshold`, `LUT`。 |
| Border/filter | `copyMakeBorder`, `filter2D`, `sepFilter2D`, `boxFilter`, `blur`, `GaussianBlur`。 |
| Grad/morphology | `Sobel`, `Canny`, `erode`, `dilate`, `morphologyEx`。 |

核心指标：

- `ms/call`：用户最直观的延迟。
- `MPix/s`：图像算子主指标。
- `GB/s`：内存带宽型路径辅助指标。
- `tail_ratio`：SIMD 尾部比例，尤其关注非 16/32 对齐宽度。
- `allocation_mode`：`reuse` / `recreate`，用于拆公共入口分配成本。
- `dispatch_path`：`scalar_fallback` / `opencv_ui` / `platform_fastpath`。

目标 target：

```text
cvh_benchmark_imgproc_header
```

### `pipeline`

Pipeline 的内部回归 target 是 `cvh_benchmark_pipeline_header`；与 OpenCV 完整预处理链
对比时使用 `cvh_benchmark_pipeline_compare`。后者默认不构建，且只在
`CVH_ENABLE_OPENCV_COMPARE=ON` 时引入 OpenCV。PF1–PF6 的参数由
`pipeline_model_input_cases.csv` 冻结，不能在看到结果后修改主矩阵。

## Common CSV Schema

新 benchmark 尽量收敛到同一批字段。现有专项 benchmark 可以先保持原 schema，但新 runner/report 应能映射到下面的标准字段。

| Field | 含义 |
|---|---|
| `schema_version` | canonical Mode A CSV 的兼容版本。 |
| `mode` | `internal` 或 `opencv_compare`。 |
| `suite` | `core_mat` 或 `imgproc`。 |
| `module` | `core` / `imgproc`。 |
| `op` | 算子名。 |
| `variant` | 插值、border、kernel size、color code 等变体。 |
| `depth` | `CV_8U` / `CV_32F` 等。 |
| `channels` | 通道数。 |
| `layout` | `continuous` / `roi` / YUV layout 等。 |
| `shape` | 人类可读尺寸。 |
| `pixels` | 输出像素数；core 非图像 case 可为元素数。 |
| `implementation` | Mode A 产品行使用 `cvh_headers`，专项诊断可使用 `scalar_fallback` / `opencv_ui_fastpath`；单算子对比使用 `cvh_auto`、`cvh_ui` 或 `cvh_scalar`，对照为 `opencv`。 |
| `dispatch_path` | 实际命中的内部路径。 |
| `allocation_mode` | `reuse` / `recreate` / `none`。 |
| `tail_ratio` | 当前 SIMD lane 下每行标量尾部比例。 |
| `warmup`, `iters`, `repeats`, `threads` | 采样参数。 |
| `min_ms`, `median_ms` | 最小值和中位数。 |
| `mpix_per_sec`, `melems_per_sec`, `gb_per_sec` | 吞吐指标。 |
| `checksum` | 防止编译器消除和粗粒度结果一致性检查。 |
| `status`, `note` | 支持状态和跳过原因。 |

## Profiles And Gates

| Profile | 用途 | 建议采样 | Gate |
|---|---|---|---|
| `quick` | 本地开发和 PR 预检查。 | 小到中尺寸，短采样。 | internal regression 可 fail。 |
| `stable` | 合并前或阶段收口。 | 更多 repeats，固定线程，固定机器。 | internal regression 可 fail。 |
| `full` | 周期性扫描。 | 全尺寸矩阵和更多边界 case。 | 默认 log-only。 |
| `micro` | 拆内核成本。 | 单内核、单职责。 | 不直接作为产品性能 gate。 |

建议 gate：

- `quick` 用于本地预检，默认上限为 8%。
- `stable` 按[配对验收](#配对验收)判定。ARM64 保留用例的三轮 5% 极差
  是单独的[稳定性检查](../doc/cpu-optimization.md#stability-check)。
- OpenCV 全量速度比用于报告，不能覆盖内部回退。

## Measurement Rules

- Release 构建，尽量固定编译器和 CMake 选项。
- 单线程优先；多线程只在明确测试并行路径时启用。
- 同一份输入在同一 case 内复用。
- 同时记录 `reuse` 和 `recreate`，避免把 `Mat::create` 成本误判为 kernel 成本。
- micro benchmark 只解释瓶颈，不代表用户可见 API 性能。
- 每个结果必须带 metadata；没有 metadata 的 CSV 只能作为临时诊断。

## Cleanup Rules

- 新生成结果放入 `benchmark/results/` 或 `benchmark/opencv_compare/results/`，不再放在 `benchmark/` 根目录。
- `benchmark/*.csv` 视为历史阶段产物，不再作为长期文档入口。
- OpenCV compare 的滚动 `current_*` 文件是生成产物；审核过的日期命名快照将
  英文 Markdown、raw CSV 和 metadata 一起跟踪在
  `benchmark/opencv_compare/results/`。
- `core_mat` / `imgproc` 聚合 target 是产品 benchmark；专项 target 只在
  聚合覆盖等价后裁剪。
