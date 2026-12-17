# `benchmark` Framework

这个目录的目标不是临时跑几个数字，而是给 `cvh` 建立一套可以长期演进的性能判断系统。框架围绕两个模块展开：

- `core`：以 `Mat` 和基础数组算子为中心。
- `imgproc`：以图像预处理/后处理常用算子为中心。

框架同时支持两种 benchmark 模式，Pipeline 作为独立 suite 复用同一输出合同：

- **内部回归模式**：旧版本 header-only 和当前版本 header-only 对比，用来指导提速过程。
- **OpenCV 对比模式**：当前 header-only 实现和官方 OpenCV 主仓库实现对比，用来展示差距和选择优化优先级。

## P8 候选版本测量

在干净的独立工作区执行。把 `CVH_OPENCV_DIR` 指向已在 `build-slim` 编译好静态
Core 和 Imgproc 的固定参照仓库，并为 `CVH_COMPARE_BUILD_DIR` 选择与该配置匹配的缓存。
输出目录必须尚不存在。脚本保留三轮内部对照、Auto、UI、Scalar 和三轮 Pipeline 记录。

```bash
scripts/measure_candidate.sh 5aded649ee81374e32b51fc4bbdd376daa860009 build-p8-evidence
```

仅重跑内部对照时追加 `--internal-only`，无需 OpenCV。先编译全部程序并保存摘要，再按 AB、BA、AB 执行
两套完整基准，A 为基线，同时保留 CPU 型号、二进制摘要、逐轮判定和原始 CSV。
单独复测 Pipeline 时追加 `--pipeline-only`。每次测量使用新的输出目录。
首轮三对超限、证据有误或最大减速超过 4% 时，再补 BA、AB、BA 三对。4% 仅触发补测。
脚本执行成功表示测量结束。运行 `python3 -B benchmark/internal/evidence.py build-p8-evidence --require-pass`
可依据原始 CSV 复算并检查是否阻断。参见[报告器退出码](#internal-report-validation)
及[双平台同源对照与短调用诊断](opencv_compare/results/2026-12-17-p8-gate/README.md)。

默认 CMake 基准直接调用原计时函数。分组、长批次与 `--ops LAYOUT` 由
`benchmark/internal/build_revision.sh` 单独编译，并在构建记录中标记
`CVH_BENCHMARK_PAIRED_TIMING=1`。两侧使用同一份基准程序源码及各自的产品头文件。
诊断采集不改变正式判定。复现命令见[短调用记录](../doc/cvh-p8-g2a.md)。

[计时隔离、Core 优化与双平台验收](opencv_compare/results/2026-12-17-p8-followup/README.md)、
[ARM64 单通道平方和与双平台验收](opencv_compare/results/2026-12-15-p8-arm64/README.md)、
[分块平方和复验与双平台汇总](opencv_compare/results/2026-12-15-p8-squares/README.md)、
[按行归约、掩码复制与轮廓查找首版](opencv_compare/results/2026-12-15-p8-rows/README.md)、
[单通道修正与创建耗时复核](opencv_compare/results/2026-12-15-p8-f32/README.md)、
[Core 热点与标量 MIN 回退](opencv_compare/results/2026-12-15-p8-core/README.md)、
[Linux 与 Apple M5 稳定性复查](opencv_compare/results/2026-12-15-p8-variance/README.md)、
[ARM64 与 x86 复测](opencv_compare/results/2026-12-14-p8-dispatch/README.md)、
[十项热点复查](opencv_compare/results/2026-12-14-p8-residual/README.md)、[P8 性能复测](opencv_compare/results/2026-12-14-p8-recovery/README.md)
与[首轮候选报告](opencv_compare/results/2026-12-14-p8-candidate/README.md)使用同一内部基线。
每轮按原脚本 `candidate_ms / baseline_ms - 1.0 > 0.08` 逐行判定。
连续三轮超限用于安排排查顺序，单轮失败和校验和变化全部保留。

## Mode A: Internal Header-only Regression

内部回归模式回答的问题是：这次改动让 `cvh` 自己变快了，还是变慢了？

约束：

- 只比较 header-only 产物，不依赖 OpenCV，不依赖需要编译的 `.cpp` 扩展层。
- baseline 和 candidate 必须使用同一组 case、同一套输入生成规则、同一套编译参数和同一台机器。
- baseline 可以来自旧 commit、上一版发布产物、或同一二进制内强制 scalar fallback 的诊断行。
- baseline 和 candidate 都使用各自 commit 的 canonical
  `cvh::headers` benchmark target。
- 结果用于本项目优化决策，可以作为 CI gate。

推荐输出位置：

```text
benchmark/results/internal/<suite>/<profile>/baseline.csv
benchmark/results/internal/<suite>/<profile>/current.csv
benchmark/results/internal/<suite>/<profile>/report.md
benchmark/results/internal/<suite>/<profile>/meta.json
```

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

cmake --build build-bench -j --target \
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
cmake --build build-bench -j --target cvh_benchmark_core_mat_header

./build-bench/cvh_benchmark_core_mat_header \
  --profile quick --dispatch scalar --threads 1 \
  --output benchmark/results/internal/core_mat/quick/scalar.csv

./build-bench/cvh_benchmark_core_mat_header \
  --profile quick --dispatch auto --threads 1 \
  --output benchmark/results/internal/core_mat/quick/opencv_ui.csv
```

`dispatch_path` 记录公共 API 最终命中的 `scalar` 或 `opencv_ui`，不以 target
名称推测实际执行路径。

P-ACC-8 的 GEMM 归因可以只运行 square/skinny/wide 矩阵和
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

runner 已支持通过 `git worktree` 拉起旧版本，例如：

```text
benchmark/internal/run_header_regression.sh --baseline-ref <git-ref> --suite core_mat --profile quick
benchmark/internal/run_header_regression.sh --baseline-ref <git-ref> --suite imgproc --profile quick
```

### Internal Report Validation

`benchmark/common/benchmark_report.py internal` 保留 schema v2 的原始比较数、超限数、增删项、
前 20 项和加速比。`legacy_exit_code` 记录原浮点公式的结果。对非正或无效的 `median_ms`，
保留配对计数，记录错误，不计算比值。`exact` 按 CSV 的十进制原值计算，列出与原公式不同的键和原值。
精确判定只用于诊断，不能抵消原有的超限。

`validation` 单独记录数据错误、校验和变化和调度变化。校验和允许为零。跨版本变化需要逐键复核，
同一版本的校验和或调度漂移直接标为无效。`dispatch_path` 是 CSV 的路径标签，无法证明实际使用的 ISA。
报告器退出 0 表示数据检查与原门槛均通过且没有待核对的校验和。退出 1 表示报告已生成，但存在超限、
数据错误或待核对的结果。退出 2 表示参数、文件、结构异常或没有共同支持的用例。
`scripts/measure_candidate.sh` 保留退出 1 的报告并继续采集。采集成功仍需逐份查看门槛结果。

P8 采集显式启用 `--p8-stable`。用例清单取自四版 144 份原始 CSV，按完整键、状态、像素数、
元素数组成的元组排序，以紧凑 JSON 编码后取 SHA-256，见 [gate_policy.json](gate_policy.json)。
清单包含 716 个 Core 键、204 个支持的 Imgproc 键和 1 个明确不支持的键。两侧同时删项也会报错。
后续各轮通过 `--reference-prefix` 分别与首轮同侧检查。使用新目录输出，避免改写原始归档。

在仓库根目录运行以下命令可验证报告器并回放 72 份历史摘要。

```bash
python3 -B -m unittest discover -s test/ci -p 'test_benchmark_report.py'
```

## Mode B: OpenCV Upstream Compare

OpenCV 对比模式回答的问题是：当前 `cvh` header-only 实现和官方 OpenCV 主仓库还有多大差距？

约束：

- 对比对象只包括 `cvh::headers` 的 UI-forced 运行结果和官方 OpenCV `core` / `imgproc`。
- CVH 侧固定 `OpenCVUIOnly`，实现名为 `cvh_ui`；发现 NEON/AVX2 tag 或 UI-required case 未命中 `opencv_ui` 时直接失败。
- 这个模式默认是 report/log-only，不作为每个 PR 的硬 gate。
- 每份结果必须记录 `cvh` commit、OpenCV commit、编译器、平台、CPU、线程数、profile 和 CMake 选项。
- 不生成 scalar、NEON-only、AVX2-only、`native` 或 `lite` 产品实现行。

本地 OpenCV 源码或 slim benchmark checkout 通过环境变量提供，例如：

```text
CVH_OPENCV_DIR=/path/to/opencv-bench-slim
```

仓库自带 runner 的默认位置是：

```text
benchmark/opencv_compare/opencv-bench-slim
```

推荐输出位置：

```text
benchmark/results/opencv/<suite>/<profile>/compare.csv
benchmark/results/opencv/<suite>/<profile>/report.md
benchmark/results/opencv/<suite>/<profile>/meta.json
```

目标实现名：

| Implementation | 含义 |
|---|---|
| `cvh_ui` | `cvh::headers` + forced `OpenCVUIOnly`。 |
| `opencv` | 同机同编译模式下的官方 OpenCV。 |

现状：

- `benchmark/opencv_compare/` 已经可以生成 `cvh vs OpenCV` 报告。
- P2-P0 的 17 个操作族已接入 26 条同参数 upstream 对比 case，可以
  通过 `--ops PHASE2_P0` 独立运行，不必重跑全部历史矩阵。
- 该目录已经裁剪为纯 header-only compare：只用 `cvh_ui` 对比 OpenCV。

Pipeline 使用独立的完整链 compare target，不受上述单算子 `OpenCVUIOnly` 实现名约束：

```bash
cmake -S . -B build-pipeline-proof-opencv \
  -DCMAKE_BUILD_TYPE=Release \
  -DCVH_BUILD_TESTS=OFF \
  -DCVH_BUILD_BENCHMARKS=ON \
  -DCVH_ENABLE_OPENCV_COMPARE=ON \
  -DOpenCV_DIR=/path/to/opencv/build

cmake --build build-pipeline-proof-opencv \
  --target cvh_benchmark_pipeline_compare --parallel 2

./build-pipeline-proof-opencv/cvh_benchmark_pipeline_compare \
  --profile stable --cache-mode both \
  --warmup 20 --iters 50 --repeats 15 --threads 1 --ring-mib 64 --session 1 \
  --output benchmark/results/opencv/pipeline/stable/<date>-session-1.csv
```

`cvh_benchmark_pipeline_compare` 由 machine-readable
`pipeline_model_input_cases.csv` 驱动，比较 `cvh_staged`、
`cvh_fused_scalar`、`cvh_fused_auto` 和预分配的 `opencv_explicit` 完整模型输入链。
计时前会先用独立 scalar oracle 验证输出；OpenCV backend 只存在于该可选 target 的独立
translation unit，不进入 `cvh::headers`、安装包或默认 configure。它记录 hot/streaming、
实际 dispatch/ISA、完整中间图、显式临时内存和冻结误差。正式性能结论和采样门槛以
`doc/pipeline-performance-proof-plan.md` 为准。

正式 dated 结果运行前还应设置 `CVH_BENCHMARK_CVH_COMMIT`、
`CVH_BENCHMARK_CVH_DIRTY`、`CVH_BENCHMARK_CVH_SOURCE_STATE`、
`CVH_BENCHMARK_OPENCV_COMMIT`、`CVH_BENCHMARK_OPENCV_DIRTY`、
`CVH_BENCHMARK_OPENCV_SOURCE`、`CVH_BENCHMARK_OPENCV_SOURCE_STATE`、
`CVH_BENCHMARK_OPENCV_BUILD_DIR`、`CVH_BENCHMARK_OPENCV_BUILD_STATE`、
`CVH_BENCHMARK_MANIFEST_STATE`、`CVH_BENCHMARK_BINARY_STATE`、
`CVH_BENCHMARK_NUMERIC_CONTRACT`、`CVH_BENCHMARK_CPU_MODEL`、
`CVH_BENCHMARK_CMAKE_OPTIONS` 和
`CVH_BENCHMARK_COMMAND`。五个 source/build/manifest/binary state 值使用
`sha256:<64 hex>`；runner 会把这些值
写入同名 metadata。缺失值显示为
`unknown`，此时 CSV 只能作为诊断证据，不能关闭正式性能门槛。dirty working tree 应
提供稳定的 source-state fingerprint，避免只记录基线 commit 却无法还原候选源码。

三个 session 完成后，用同一维护脚本聚合，不手工选择样本：

```bash
python3 -B scripts/report_pipeline_proof.py \
  --label "candidate label" \
  --output-csv benchmark/results/opencv/pipeline/stable/<date>-aggregate.csv \
  --output-md benchmark/results/opencv/pipeline/stable/<date>-report.md \
  benchmark/results/opencv/pipeline/stable/<date>-session-1.csv \
  benchmark/results/opencv/pipeline/stable/<date>-session-2.csv \
  benchmark/results/opencv/pipeline/stable/<date>-session-3.csv
```

reporter 要求至少三个不同 session id，遇到任何 correctness failure 会停止；输出包含
逐 predicate 几何平均、deterministic bootstrap 95% CI、3% CV 稳定性门禁、PF1–PF6
家族门禁和 L1 结构证据，并拒绝覆盖已有报告。正式报告还会严格读取每个 CSV 的同名
metadata，拒绝 `unknown`、source/build identity 跨 session 不一致或 metadata/CSV
参数不一致；`--allow-incomplete-metadata` 只用于重放历史诊断，使用后生成的报告不会
关闭正式性能门槛。formal 模式接受历史 schema v3 或当前 schema v4、`stable:both`、Release、
`warmup>=20`、`iters>=50`、`repeats>=15`、单线程、`ring_mib>=64`、3% CV 和至少
10,000 次 bootstrap；commit、dirty declaration 与全部 state digest 也会做格式检查。
aggregate CSV 显式写 `evidence_class`/`metadata_gate`，并生成 companion metadata 来绑定
输入 CSV/metadata 与输出 CSV/Markdown 的 SHA-256。

source/build state 的生成集合必须随 dated evidence 记录，不能只给一个无定义 hash。
2026-08-20 Linear 证据采用：cvh state 覆盖排序后的 tracked/untracked CMake、产品头、
benchmark、script 和 test 源文件（排除 build/results/Markdown）；OpenCV source state
覆盖排序后的 tracked 与未忽略 untracked 文件；OpenCV build state 覆盖该次
`CMakeCache.txt`、`libopencv_core.a` 和 `libopencv_imgproc.a`；manifest 与 compare
executable 直接做 SHA-256。具体 digest、命令与 raw/final 关系由同日 evidence index
维护。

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

专项迭代可以重复传入 `--case ID`，只运行当前 profile 已包含的 manifest case；未知 ID
或被 profile 排除的 ID 会直接失败，不能静默得到空结果。Pipeline compare schema v3 在
v2 基础上增加 `build_config`、`ring_mib`、candidate/actual kernel 和
`prepared_table_bytes`；schema v4 再增加 `numeric_contract`、`oracle_contract`、
`oracle_checksum`、`oracle_match`、`recipe_id`、`recipe_contract_version` 和
`recipe_fingerprint`。非 Recipe staged/OpenCV 行固定写
`not_reported/0`，Recipe fused 行写实际只读身份，不能从平台或 kernel 名推断数值合同。
最后一项 table 指标统计 Plan 持有的 prepare-time table 逻辑 payload。
`scripts/report_pipeline_proof.py` 分别接受完整的 v2、v3 或 v4 session 集，但拒绝把不同 schema
混在同一 aggregate 中，并且只为完整、恰好包含 PF1–PF6 的 session 生成家族报告。
`--case` 输出是候选诊断证据，不能直接生成或关闭 PF1–PF6 家族门槛。

Pipeline Normalize 单一 reciprocal 合同使用独立的跨 revision 证据流，不在产品 binary
恢复 Exact/Fast mode。决策参数由
`pipeline_normalize_cross_revision_decision.json` 预先冻结；同一个维护脚本提供 producer、
orchestrator 和 reporter：

```bash
python3 -B scripts/pipeline_normalize_cross_revision.py self-test

# 分别在两台尚未开始测量的 ARM Linux 设备生成硬件绑定 probe。
python3 -B scripts/pipeline_normalize_cross_revision.py probe-device \
  --device-id edge-a-serial --device-class rk3588 \
  --output /path/to/registry/edge-a.probe.json

# 汇总两份 probe，冻结恰好两个 campaign 及其输出目录；在首次测量前发布命令打印的 SHA-256。
python3 -B scripts/pipeline_normalize_cross_revision.py create-registry \
  --experiment-id normalize-reciprocal-edge-v1 \
  --baseline-source /path/to/exact-worktree \
  --candidate-source /path/to/reciprocal-worktree \
  --device-probe /path/to/registry/edge-a.probe.json \
  --slot-campaign-id edge-a \
  --slot-output-dir /path/to/evidence/edge-a \
  --device-probe /path/to/registry/edge-b.probe.json \
  --slot-campaign-id edge-b \
  --slot-output-dir /path/to/evidence/edge-b \
  --output /path/to/registry/formal-registry.json

python3 -B scripts/pipeline_normalize_cross_revision.py orchestrate \
  --campaign-id edge-a \
  --registry /path/to/registry/formal-registry.json \
  --registry-slot edge-a \
  --baseline-source /path/to/exact-worktree \
  --baseline-build /path/to/build-perf-baseline \
  --candidate-source /path/to/reciprocal-worktree \
  --candidate-build /path/to/build-perf-candidate \
  --opencv-source /path/to/opencv \
  --device-id edge-a-serial \
  --device-class cortex-a-class \
  --output-dir /path/to/evidence/edge-a
```

正式 campaign 强制预发布 registry、两个 clean full commit、与各 source worktree 对应的
独立 Release build、完整 compiler/flags/toolchain identity、字节一致的 harness 和 manifest，
并执行 7 个 session、固定 7 个 attempt、零重试的交替 AB/BA 顺序。registry 同时冻结
baseline 是 candidate 祖先的 Git lineage、完整 candidate diff/hash 和 Normalize product
changed-path allowlist。registry 使用 DMI/device-tree/SoC serial 等硬件根生成 physical
fingerprint，`/etc/machine-id` 只作辅助记录；class fingerprint 不包含 logical CPU count，
也不依赖用户填写的 device label；
两台相同物理设备或相同设备类别不能靠改名满足双设备门槛。任何失败都停止 campaign；
已有 CSV、metadata、stdout/stderr、attempt 或报告一律拒绝覆盖。Apple macOS 或 dirty
source 只能显式加 `--diagnostic`，不能升级为边缘设备证据。

正式输出目录必须是测量进程独占、其父目录不被不受信任进程并发改名或替换的本地目录。
compare runner 在该目录内用随机名独占创建临时文件，拒绝跟随 symlink，完成
flush/fsync 后以 hard-link no-replace 发布，并在发布前后校验文件 identity；metadata 先
发布，CSV 最后作为主完成标记。该合同防止已有文件、悬空 symlink 和普通并发重跑造成
覆盖，但不把一个由外部不受信任进程共同写入的目录当作安全证据存储。

`report` 必须同时传入同一 `--registry` 和其中恰好两个 `--campaign-dir`；缺一个 slot、
替换 campaign、混入 standalone producer 或断开任一 attempt/evidence hash chain都会拒绝，
且报告阶段会重新读取原始 CSV/metadata，而不信任 evidence JSON 中的缓存汇总。结果逐设备
独立判定，不跨设备平均。至少两类 ARM64 Linux 设备分别通过后，性能门才可能为 pass；
candidate assembly、冻结模型/数据集质量和等价 reciprocal OpenCV 仍需各自的
machine-readable evidence。任一文件缺失时，最终 release decision 固定为 `blocked`，
不会把性能结果误记为完整产品通过。工具能证明给定预注册集合内部没有择优替换；registry
SHA 必须在首次测量前发布或进入不可改归档，才能防止事后另建 registry 挑选结果。

同一 schema-v4 runner 从 fused Recipe 的只读 contract version 决定独立 oracle 和 OpenCV
等价链：旧合同显式执行 subtract→divide，新合同在准备期计算 inverse 后执行
subtract→multiply。选择同时进入每行 `algorithm_path` 和 companion metadata；candidate
不能继续依赖 Exact oracle 的宽容差通过正确性检查，OpenCV 也不能使用会改变舍入点的
affine `convertTo/transform` 代替这两种公式。

schema v4 的 `oracle_contract`、`oracle_checksum` 和 `oracle_match` 是正式数值门禁。三个
cvh 实现必须把完整输出逐 bit 匹配 contract-selected 独立 scalar oracle，并写
`oracle_match=bitwise`；OpenCV 仍用既有容差验证 resize/letterbox 几何差异，但会从其实际
生成的 U8 geometry buffer 独立执行同一 Normalize 公式，要求最终 F32 输出逐 bit 匹配并
写 `oracle_match=normalize-bitwise`。两类行都必须满足 `checksum == oracle_checksum`。
因此 1-ULP 的 Exact/reciprocal 混用不会再被 `1e-5` 容差吞掉；tail、padding、YUV 和
quantized 产品路径的完整覆盖继续由 Normalize 合同计划 N3/N4 的逐 bit 单测关闭，不能
用 PF1--PF6（仅 packed F32）的 benchmark 代替。

外部门禁使用 schema-v2 evidence envelope，并绑定 decision、candidate commit/source、
harness、manifest、实际文件路径与完整 SHA-256。等价 OpenCV gate 会从每个 raw schema-v4
`samples_ms` 重算 p50/CV/session ratio、aggregate 与家族门槛，不信任 CSV 自报的 speedup。
assembly 和 model-quality 在 N0 暂时 fail-closed：前者要等 N3 的 binary-derived opcode
auditor，后者要等 model/dataset/threshold/evaluator 在运行前冻结；在此之前即使提交
`status=pass` 也会被拒绝，最终 release 只能保持 `blocked`。启用这两项 validator 时必须把
同一 harness-only 更新回灌到 Exact measurement baseline，不能拿当前 blocked harness 与
candidate 直接比较。只有声明字符串或未绑定 report hash 永远不能把 release decision
变成 pass。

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
| `implementation` | Mode A 产品行使用 `cvh_headers`，专项诊断可使用 `scalar_fallback` / `opencv_ui_fastpath`；Mode B 只使用 `cvh_ui`, `opencv`。 |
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

- 内部回归 quick：默认允许最多 `8%` slowdown。
- 内部回归 stable：对已接受 fast path 应收紧到 `5%` 左右；噪声大的平台可 log-only。
- OpenCV 对比：默认不 fail，只输出 `OpenCV/CVH` 和 unsupported cases。
- 只有当某个 fast path 已经以 benchmark 证据进入支持表，才为它设置硬性性能门槛。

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

The framework is implemented. Current behavior is owned by this README, the
OpenCV compare README, executable scripts, and the result schema rather than a
completed rollout plan.
