# cvh P8 工作计划：修复兼容性问题并交付 v0.1.0

更新于 2026-12-22 · [第 19 节](#19-矩阵乘法复核三通道转置与图像热点)已完成双平台复核。性能未达标，暂不发布。

**本轮结论**　[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50966163638) 在 `10d7de2` 上六项通过。与性能候选 `c0e16e0` 相比仅调整测试计数及文档。[G47](cvh-p8-g47.md) 和[原始数据](../benchmark/opencv_compare/results/2026-12-22-p8-simd/README.md)记录了转置、正态随机数、Sobel、透视插值、矩阵乘法及 Pipeline 对照。M5、EPYC 9V45 内部原判超限分别为 545、145 对，Pipeline 通过 2/12、4/12，M5 同一程序独立复测为 1/12。优先复核 Linux 稀疏连通域及行最小值，保留原发布门槛。

**G40 结论**　`fd29f29` 的[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50953161957)六项作业通过。[G40](cvh-p8-g40.md) 与[原始数据](../benchmark/opencv_compare/results/2026-12-22-p8-layout/README.md)记录了 Linux 高斯滤波复核、三通道转置和 M5 单精度矩阵乘法。M5 和 EPYC 9V45 的内部原判超限 726、257 对，Pipeline 分别通过 4/12、2/12。M5 独立复测为 0/12，保留主测和复测的全部记录。

**G35 结论**　`a2e1c7f` 的[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50789991595)六项作业通过。
[G35](cvh-p8-g35.md) 和[原始数据](../benchmark/opencv_compare/results/2026-12-21-p8-pixel/README.md)记录了 JET、浮点 remap、双边滤波与 PF6 的改进。M5 和 EPYC 9V45 内部原判分别有 905 和 196 对超限，Pipeline 通过 0/12 和 1/12。M5 的独立复测通过 3/12，保留主测判定和原门槛。

**G29 结论**　`3e5687b` 的[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50754686053)通过。
[G29](cvh-p8-g29.md) 与[原始数据](../benchmark/opencv_compare/results/2026-12-21-p8-filters/README.md)记录了三版实测。内部原判在 M5、Intel Xeon Platinum 8573C 上分别有 751 和 108 对超限。
两机 Pipeline 分别通过 2/12、10/12。保留原有门槛。

**G6 结论**　`6117e29` 的[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50036692371)六个作业通过。
[双平台报告](../benchmark/opencv_compare/results/2026-12-17-p8-followup/README.md)保留原有逐轮 8% 限制。
M5 有 451/5,520 对超限，另有两对无效，EPYC 9V45 有 249/5,520 对超限。
[综合验收](cvh-p8-g6.md)记录接入、校验和、剩余回退与发布判定。
[设计评审](cvh-v0.1-p8-performance-gate-design.md)与第 12 节记录规则和历史回放，第 13 节列出各步证据。

**历史候选**　`742cfe4` 的[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49505834569)、
上游差分和三种接入方式通过。[双平台报告](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/README.md)
记录了两次平方和回退及修复。正式三轮中，M5 与 Xeon 的目标归约、掩码复制、NaN 替换和轮廓均达标。
全量性能门槛仍未通过。第 11 节列出 Linux 的 reshape、M5 的 findNonZero 和创建回退。
按授权只提交并推送独立分支，不合并、不创建标签、不发布。

[项目评审](cvh-v0.1-project-review-2026-12-14.md)中的 U8 Linear 从 32/72
提高到优化开启、关闭各 72/72。尺寸舍入、父图像采样和 Pipeline 放大边缘的反例
均已纳入回归。每批次的失败记录和复验结果见第 7 节。

## 1. 工作顺序与状态

| 阶段 | 状态 | 交付物 | 完成依据 |
| --- | --- | --- | --- |
| P8.0 正确性修复 | 完成 | 可复现的反例、实现修复、回归结果 | A0–A7 逐项验收 |
| P8.1 加强差分测试 | 完成 | 高频算子的独立参考、路径对照、上游差分 | 每个已覆盖场景能追溯到测试和执行结果 |
| P8.2 跨平台验证 | 完成 | 三平台持续构建、测试和安装消费记录 | P7.3 平台清单 |
| P8.3 用户接入与打包 | 完成 | 可运行示例、接入指南和源码包 | P7.2 接入与打包清单 |
| P8.4 候选版本性能基线 | 完成基线，性能门槛未通过 | ARM64 和 x86-64 报告、原始数据与元数据 | P7.4 性能清单 |
| P8.4 后续性能回退复查 | 已完成复测，仍有回退 | 同一基线的双平台数据、原始校验和与差分验证 | 第 8 节 R1–R4 |
| P8.4 剩余热点复查 | 复测完成，逐轮门槛未通过 | 10 项跨平台热点、上游验证、原始数据 | 第 9 节 R5–R7 |
| P8.4 低负载与跨主机复查 | 完成复查，仍有回退 | Linux 三项、AMD 复核、Apple 低负载对照与 Pipeline | 第 10 节 R8–R10 |
| P8.4 创建、归约与图像热点 | 完成验收，整体性能未达标 | 同机单变量、差分、双平台归档与验收 | 第 11 节 R11–R14 |
| P8.4 性能门槛设计 | G1、G2 完成 | 回放存量数据，明确复测、归因与发布判定 | 第 12 节 |
| P8.4 性能门槛后续实施 | G2–G6 已执行，门槛未通过 | 短调用诊断、ARM64 扫描、共享视图、U8 转换、双平台报告 | 第 13 节 |
| P8.5 发布 0.1.0 | 本地预检完成，暂不发布 | 版本、发布说明、归档和独立校验结果 | 发布计划第 7 节 |
| P9 端侧 AI 应用 | 候选 | 真实模型、设备和输入链的端到端证据 | 按应用需求单独立项 |

本文跟踪 P8 执行批次。[原发布计划](cvh-v0.1-release-readiness-and-next-stage-plan.md)
继续维护 P7.2–P7.4 的验收状态和最终发布决定。P8.2 与 P8.3 可以并行，示例可直接用于
平台验证。待正确性、平台和接入工作收敛后，再用同一候选版本完成 P8.4 和 P8.5。

开始、完成、阻塞或回退时，及时更新对应批次的状态，附上版本、配置、结果和剩余问题。
涉及既有发布条件时同步更新原清单。评审时已有的测试结果只作为基线。

## 2. P8.0 正确性修复

### 基线与复现条件

评审使用 `main@8d2cb98` 加当时的本地改动，对照相邻 OpenCV `d48bf69f65`。
在 macOS ARM64 上，已有 Release CTest 29/29 通过，但额外抽查发现以下差异。
完整尺寸表、输入和输出见[评审第 3 节](cvh-v0.1-project-review-2026-12-14.md)。

| 检查 | 修复前观测 | 验收目标 |
| --- | --- | --- |
| 至少一轴放大的 36 组 U8 Linear | 0/36 通过 | 每种优化配置均为 36/36 |
| 两轴缩小的 36 组 U8 Linear | 32/36 通过，4 组 C4 超差 | 每种优化配置均为 36/36 |
| 2×2 放大到 4×4，左上角为 100，其余为 180 | 普通算子与 Pipeline 左上角均为 55 | 两条路径均返回 100，并核对全图 |
| 5×5、空目标尺寸、两个比例均为 0.5、Nearest | cvh 为 3×3，参照为 2×2 | 输出形状和采样位置与参照一致 |
| 5×5 父图的中心 3×3 ROI | 补边、均值滤波和高斯滤波忽略父图邻域 | 逐算子比较隔离开关下的完整输出 |

72 组仅统计普通 `resize`。使用 12 对尺寸、C1/C3/C4、种子 `0x9e3779b9` 和
`0x12345678`。沿用[上游校验器](../test/opencv_contract/opencv_contract_backend.cpp)
中 U8 Linear 每字节最大绝对误差 1 的约定。原有逐字节一致的专项测试继续执行更严格的要求。

### 批次清单

| 批次 | 状态 | 工作与验收 |
| --- | --- | --- |
| A0 固化反例 | 完成 | 在现有差分和模块测试中保存上述场景。记录版本、尺寸、通道、种子、首个差异位置和实际值。确认修复前能复现，保留原先通过的对照组 |
| A1 修复放大边界 | 完成 | 检查半像素映射在首行、首列产生负权重的情况，统一通用、U8 与 NEON 路径。通过 36 组放大用例，补测单行、单列、奇数尺寸及 F32 |
| A2 排查 C4 缩小 | 完成 | 分别复现 320×320 和 640×480 到 224×224 的差异。先区分坐标、系数、通道寻址和舍入影响，再修改实现。全部 36 组缩小通过 |
| A3 对齐比例缩放 | 完成 | 核对目标尺寸舍入和比例采样。覆盖半整数、极小正比例、显式目标尺寸优先和无效参数，比较形状、像素与异常 |
| A4 明确 ROI 采样范围 | 完成 | 评估复用 Sobel 的父图采样逻辑。验证中心、贴边、原点、嵌套 ROI、外部内存及非连续步长，隔离模式只读子图 |
| A5 修复补边与滤波 | 完成 | 逐项对照 copyMakeBorder、boxFilter、GaussianBlur。上游端从相同父图创建 ROI，保留父图邻域。单独解释高斯滤波在隔离模式下仍相差 1 的原因 |
| A6 对齐 Pipeline | 完成 | 对照 Resize 与 Letterbox 的分阶段、融合、Recipe 输出。覆盖放大、混合缩放、填充、尾部和量化边界，复验坐标逆变换、预执行计划复用和运行期零分配 |
| A7 完整回归 | 完成 | 汇总优化开关、强制路径、模块与全量测试、ASan/UBSan、独立头文件、多翻译单元链接、安装消费及受影响性能用例的结果 |

**建议执行顺序**为 A0 后分别推进 A1–A3 和 A4–A5。A6 复用已经确认的几何规则，
A7 汇总所有结果。C4 缩小和隔离模式下的高斯误差均已定位，最小复现保留在测试中。

### 开发与验证入口

- 差分测试复用 [OpenCV 对照入口](../test/opencv_contract/opencv_contract_smoke_test.cpp)
  和独立的 OpenCV 后端。普通产品目标继续保持纯头文件，且无需链接 OpenCV。
- 模块回归放入 [Resize 测试](../test/imgproc/geometry/resize_test.cpp)、
  [滤波测试](../test/imgproc/filtering/)及 [Pipeline 测试](../test/pipeline/)。
  修复时同时检查[单测参考公式](../test/imgproc/support/resize_test_utils.hpp)和
  [Pipeline 对照程序](../benchmark/pipeline_compare_header_benchmark.cpp)，避免重复同一错误假设。
- 构建前按[仓库约定](../AGENTS.md)检查已有缓存。以下命令适用于已开启测试与
  OpenCV 对照、且 `OpenCV_DIR` 指向固定参照版本的 Release 构建。将
  `CVH_COMPARE_BUILD` 设为该目录后执行。

```bash
cmake --build "$CVH_COMPARE_BUILD" --parallel 2 --target \
  cvh_test_opencv_contract_smoke cvh_test_imgproc cvh_test_pipeline
ctest --test-dir "$CVH_COMPARE_BUILD" --output-on-failure \
  -R '^cvh_test_(opencv_contract_smoke|imgproc|pipeline)$'
```

关闭优化时也需要启用 OpenCV 对照才能复测 72 组。按配置核对测试清单，确认差分目标
实际运行。全量回归另按 [CI 说明](ci.md)执行并保留报告。

## 3. P8.1 加强差分测试

按[现有支持范围](opencv-core-imgproc-api-coverage.md)盘点测试。先覆盖几何采样和
边界处理，再扩展到颜色转换、YUV、形态学和 Mat。每类算子保留三种互补证据。

- [x] **独立参考**。对小图使用手算结果或独立公式，覆盖常量图、梯度图、单像素和极值。
  参考实现避免调用产品内部的坐标、插值或边界辅助函数。
- [x] **执行路径对照**。在可用平台比较 Scalar、OpenCV UI、NEON、AVX2 和 Auto。
  记录实际路径和回退原因，覆盖向量尾部、非对齐地址、ROI、非连续输入与原地操作。
- [x] **上游差分**。用相同输入、参数、步长和父图构造比较完整输出与异常。随机用例固定
  种子，失败时保存复现参数。先覆盖 Resize、WarpAffine、WarpPerspective、Remap，
  再检查 GaussianBlur、BoxFilter、Filter2D、Sobel、CopyMakeBorder 和 Morphology。
- [x] **接入持续验证**。将无需 OpenCV 的最小反例纳入常规测试，在有上游依赖的配置运行
  差分测试。同步[测试清单与跳过预期](../test/ci/header_gate_expectations.json)，记录仍未覆盖的组合。

### P8.1 回归清单

| 范围 | 独立检查 | 上游和调度检查 |
| --- | --- | --- |
| Resize | [单行、单列、常量、手算放大图和 F32](../test/imgproc/geometry/resize_test.cpp) | 72 组、18 项比例对照、[C3 强制路径和尾部](../test/imgproc/internal/resize_dispatch_test.cpp) |
| WarpAffine、WarpPerspective、Remap | [恒等、逆变换、半像素、奇异矩阵、别名](../test/imgproc/geometry/) | `imgproc_geometry_sampling_matches_upstream` 的浮点与定点映射、仿射与透视采样 |
| 补边、Box、Gaussian、Filter2D、Sobel | [父图裁剪后对照、外部内存、嵌套视图与原地处理](../test/imgproc/filtering/) | `roi_parent_and_isolated_filters`、3×3 半整数、固定 5×5、Box、十字核及 Sobel 上游用例 |
| 颜色、YUV、形态学 | [独立颜色参考](../test/imgproc/support/cvtcolor_test_utils.hpp)、[形态学](../test/imgproc/morphology/) | `padded_morphology_and_yuv` 使用 40 字节行距、首列偏移 1、宽 34 或 35。实测 ARM64 的 NV12/NV21 Auto 与 NeonOnly 进入 NEON，其余请求回到 Scalar |
| Mat、GEMM 与 Pipeline | [Mat](../test/core/mat/)、[预处理](../test/pipeline/pipeline_test.cpp) | Core 类型、布局、数值边界与上游逐项比较。GEMM 使用独立 ISA 测试，Pipeline 使用分阶段参考与分配计数 |

上游用例均在 [OpenCVContractSmoke](../test/opencv_contract/opencv_contract_smoke_test.cpp)。
普通产品无需链接 OpenCV。未穷举全部核尺寸、颜色空间、通道数与祖先 ROI 的笛卡尔积。
形态学新用例限定为隔离边界。强制请求无法用目标 ISA 执行时按实际回退路径记录。
Linux ARM64、交互式窗口和真实模型推理不在本轮运行范围。

## 4. P8.2 与 P8.3 跨平台验证和用户接入

### P8.2 平台矩阵

| 平台 | 工具链 | 重点验证 |
| --- | --- | --- |
| Linux x86-64 | GCC、Clang | 头文件、单测、AVX2/FMA、ASan/UBSan、安装消费 |
| macOS ARM64 | AppleClang | NEON 实际执行、HighGUI 编译、安装消费 |
| Windows x64 | MSVC | 头文件、单测、可用时运行 AVX2、HighGUI 编译、安装消费 |
| Linux ARM64 | GCC 或 Clang | P9 边缘设备实测，单独记录设备和运行条件 |

前三个平台接入持续验证。覆盖 C++17、C++20 兼容性和关闭优化的标量冒烟测试。
分别报告编译通过、运行通过、回退和跳过。优先核对[零分配测试](../test/smoke/cvh_pipeline_zero_allocation_smoke.cpp)
中 `posix_memalign` 的 Windows 可移植性，并验证对齐分配与释放配对。

### P8.3 用户接入与打包

- [x] 从干净的外部目录验证直接包含、安装后 `find_package` 和固定版本的
  `FetchContent`。说明 C++17、两个公开目标、标量配置和可选 GUI 依赖。
- [x] 在 `examples/` 提供使用公开 API 的示例，优先覆盖 Mat、读写与缩放转色、
  内存预处理和可选窗口。补充 Canny、轮廓、模型输入、YUV 和预先准备后的零分配执行。
  CI 编译示例，能无窗口运行的示例还要校验输出。
- [x] 更新首页快速入门、OpenCV 迁移说明和 Pipeline 教程。以新用户能在五分钟内
  跑通第一个示例为可用性目标，记录实际卡点。
- [x] 补齐 `CHANGELOG.md`、`CONTRIBUTING.md`、`SECURITY.md` 和发布检查表。
  从源码归档重新安装和消费，验证归档不依赖原仓库构建目录。

## 5. P8.4 与 P8.5 发布候选版本和正式交付

### P8.4 形成可追溯的性能基线

- [x] 在 Apple ARM64 和 Linux x86-64 分别执行内部回归与产品 Auto 对照，附强制
  UI、Scalar 诊断。同机固定线程、输入和采样参数，复用[现有基准框架](../benchmark/readme.md)。
- [x] 保留算法、请求路径、实际调度、观测到的指令集、校验和、工具链和双方源码版本。
  分开记录正确性修复造成的结果变化和性能回退，按专项计划完成稳定多轮测量。
- [x] 按[Pipeline 性能计划](pipeline-performance-proof-plan.md)分别报告热缓存与流式结果。
  使用相同插值方式和输出布局，核对几何修复后的结果。整体优势只在对应门槛通过后声明。
- [x] 补充开发者关心的三项数据。在同一示例和编译选项下记录编译时间与可执行文件大小，
  在同一输入链上记录峰值内存，区分执行计划、调用方缓冲区和临时工作区。
- [x] 新建带日期的英文报告，同步 CSV、元数据、结果索引和首页链接。保留已有报告。

### P8.5 发布检查

**暂缓发布。** `6117e29` 已验证版本号、三种接入和源码归档。
[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50036692371)通过，
[Linux 全量采集](https://github.com/zihaomu/cvh/actions/runs/50036686664)及 M5 完成复测。
[第 13 节](#13-性能门槛后续实施)与 [G6](cvh-p8-g6.md)列出未解决的性能问题。授权限于独立分支 CI。

对照[发布计划第 7 节](cvh-v0.1-release-readiness-and-next-stage-plan.md)逐项核验。
确认支持范围与测试一致、外部示例可运行、三平台结果齐全、性能回退已有解释。
核对 `VERSION.txt`、CMake 包版本、标签、变更记录和发布说明，确保源码包和校验和
可独立验证。记录候选版本与实际发布版本之间的差异，若影响结果则重跑相关验证。

## 6. P9 候选方向

首选一条真实应用链，从摄像头或图片输入，经颜色转换、Resize 或 Letterbox、
Normalize 和可选量化，直接写入推理引擎的张量。先核对模型输入与输出，再评估延迟和内存。

| 优先级 | 候选工作 | 决策依据 |
| --- | --- | --- |
| P0 | Linear 热点、NV12/NV21 到张量的融合优化 | 真实模型所需的插值、颜色和布局，端到端延迟与峰值内存 |
| P0 | 从 MNN、ONNX Runtime、NCNN 中选择首个接入示例，在 ARM Linux 实机验证 | 输入张量差异、模型输出、精度和设备实测，推理引擎保持可选 |
| P1 | Letterbox 坐标逆变换、量化精度、NMS 等后处理 | 检测框回映误差、量化边界和真实任务指标 |
| P2 | RISC-V RVV | 目标设备需求、维护成本和实机测试条件 |
| P3 | 其余 OpenCV 操作族 | 由实际应用缺口决定新增范围 |

P8 优先保持现有 Exact Normalize 语义，建议将倒数乘法迁移与几何修复分开评估。
[Normalize 专项计划](pipeline-normalize-reciprocal-contract-plan.md)继续维护其状态与验收条件。
通用 GEMM 深度优化、HighGUI 扩面和大批长尾算子留待应用需求明确后再安排。

## 7. 执行记录

- 2026-12-14，A0 在 `main@8d2cb98` 现有工作区启动，参照 OpenCV `d48bf69f65`。

- A0 在 AppleClang 21 ARM64 Release 开启优化时确认新增 5 项测试失败。7×5 → 14×10 C1、种子 `0x9e3779b9` 首字节为 19，参照为 66。320×320 → 224×224 C4 同种子偏移 34 为 149，参照为 151。小图、比例和 ROI 均复现评审差异。

- A1–A3 在 ARM64 Release ON 通过 72/72 与 18 项比例对照。C4 偏差来自上游 ARM Carotene 的 7 位系数与先纵后横两次舍入。用户授权提交现有改动、推送独立分支运行 CI，暂不打标签或发布。

- Release OFF + 上游对照 35/35 通过，含 72 组普通 Resize。ROI 梯度图逐字节对照 216/216。修复隔离模式的 3×3 默认高斯核，从近似指数系数改为 `[1,2,1]/4`。Pipeline 两项原有 FMA 测试仍把首行 2 外推为 0，需同步校准独立预期并保留内部舍入检查。

- P8.1 新增非连续、非对齐输入，分别强制 Auto、Scalar、UI、NEON、AVX2。NV12 在偏移 4 得到 70、上游 69，NV21 在偏移 14 得到 11、上游 12。修正 BT.601 有限范围解码系数与舍入精度后，两种配置 37/37 通过。形态学隔离对照与高斯半整数对照通过。模块比较器改为逐行尊重步长。P8.2 首次工作流 `49235453775`，x86 定时入口因长期不活动被停用，已在主 CI 复用原脚本。

- `8a77ed7` 合并上述修正，Release ON 的 Imgproc 和 Pipeline 模块通过，原半整数边界用例扩为核对全部 5 行。P8.2 由更新后的 [CI](https://github.com/zihaomu/cvh/actions/runs/49235933891) 取代早期运行，P8.4 [Linux 测量](https://github.com/zihaomu/cvh/actions/runs/49235903048) 使用同一提交和 `5aded64` 基线。P8.5 仅进行本地归档预检。

- `8a77ed7` 在外部目录分别完成直接包含（C++20、标量）、安装目录迁移（C++17、含 GUI 编译）和从远端按完整提交 FetchContent（C++17），三组均 3/3 通过。归档 `cvh-0.1.0-8a77ed7a2a28.tar.gz` 的 SHA-256 为 `daabe42f2a5a7abd9df2090805afe4308f8dd7b7162690e863378b02c5c2b15a`。首个示例的接入要点为两个包含目录、宽高顺序和多配置生成器的 Release 选项。

- ARM64 Debug ASan/UBSan 24/24，独立安装合同 15/15，Release ON Imgproc 211/211、Pipeline 54/54。直接包含、外部安装和固定提交 FetchContent 各 3/3。

- ARM64 标量配置 Core 205 通过、13 项依赖 SIMD 的检查跳过，GEMM ISA 1 通过、5 跳过。开启优化时 GEMM ISA 6/6。本机 x86-64 转译执行发现 Sobel 断言把全部通道深度都预期为 UI，实际仅 U8C1 → F32C1 有该路径。按实现分别断言 UI 与 Scalar，保留 NEON 和全部逐字节断言。x86 复验 5/5，四种构建 Imgproc 各 211/211。

- `49235933891` 的 Linux OpenCV 参照在 641×479 ROI 和 640×480 C3 三分之四尺寸、浮点 min/max 边界共 3 项失败。ARM 的 Q16/Q8 插值与通用 Q11 实现不同，x86 浮点 SIMD 与尾部对 NaN、符号零的取值规则也不同。Clang C++20 的 Sobel 调度失败已在 `8289318` 修正。

- `8a77ed7` 的 Apple ARM64 内部 stable 首轮 Core 716 项有 83 项、Imgproc 204 项有 37 项超过 8% 线。640×480 C4 缩小到 0.75 倍由 0.443775 ms 变成 0.914769 ms。逐通道 Q7 整数计算的代价明确，改为每像素四个独立 16 位字段并行混合，保留非对齐逐通道参考检查。首轮结果作为诊断保留，后续使用三轮独立内部计时。

- 候选 `4d65a69` 对应 [三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49237420546) 和 [Linux 性能](https://github.com/zihaomu/cvh/actions/runs/49237389520)。`107e6e5` 修复 x86 的浮点选择和 Q11 缩放。性能框架新增计时后校验字段 `cvh_probe`，三轮内部测量按 AB、BA、AB 排序。此前已被替代的运行不作为新候选的通过证明。

- `4d65a69` 的 Windows x64 编译器对两个无捕获 lambda 访问局部 constexpr 掩码报 C3493。Linux 和 ARM64 的程序逻辑无需更改。将掩码改成静态常量，保持原有位运算。

- `4d65a69` 在 Linux 固定参照 ON/OFF、Ubuntu Clang C++20、macOS AppleClang C++17 通过，本地 ARM64 ON 29/29、OFF 23/23、ASan/UBSan 24/24，转译 x86-64 6/6。归档无构建产物，外部三种接入各 3/3。`cb55840` 仅调整 C4 掩码的存储期，使用相同路径与 C++17 `-O3 -DNDEBUG` 编译 Resize 冒烟，ARM64 与 x86-64 汇编各自逐字节一致。[MSVC 修复后 CI](https://github.com/zihaomu/cvh/actions/runs/49238923201) 重新覆盖全部作业。

- `4d65a69` ARM64 首次正式 Pipeline 汇总拒绝 PF3/hot。六位小数的样本重算为 0.9836882513，原始比值 0.983696。保留该次原始数据，CSV 改用 double 往返精度后重新测三轮，不修改验证器或 CV 门槛。

- [Windows MSVC 19.52](https://github.com/zihaomu/cvh/actions/runs/49238923201/job/151480565981) 25/25，安装后 3/3，CMake 实测 `runtime AVX2=1` 并执行 x86 冒烟。[macOS ARM64](https://github.com/zihaomu/cvh/actions/runs/49238923201/job/151480566036) 24/24，安装后 3/3。固定参照 ON/OFF 通过。`a2b3426` 只修改记录精度和脚本，复用产品头文件。

- `a2b3426` 在 Apple ARM64 完成三轮 Pipeline 复测，144 行中 56 行变异系数超出 3%，不作整体加速结论。三轮内部对照中，C4 0.75 倍中位耗时由 0.415123 ms 降为 0.310273 ms。Core 仍有 5 行三轮均超过 8% 回退线，保留为未通过项。

- Linux Clang C++20 与 GCC 头文件作业各 25/25，Clang 安装后 3/3。Windows 默认 MSVC 配置只运行了独立的 AVX2 冒烟，默认 GEMM 二进制未编入专用内核，相关用例跳过。Linux GCC 和 Clang 已执行专用 GEMM，NEON 打包用例只在 ARM64 执行。Linux 测量 `49237389520` 在 `GEMM/NN/square_512` 第 27245 个标量处失败，上游 -0.466797，cvh -0.465340，绝对误差 0.00145721。保留内部三轮结果，独立排查累加次序。

- Linux 参照关闭 LAPACK 后使用双精度中间累加。复用 512 方阵种子 `0xB101`、`0xB202`，抽取第 53 行与第 109 列的点积。原 FP32 连续累加误差 0.00145721，分段 256 项仍超差，64 项降至 0.00016785。转译 x86-64 新增 512/513 项、普通及打包、向量块和尾部回归先失败再通过。专用 AVX2 由原生 CI 覆盖。

- [首次双平台证据](../benchmark/opencv_compare/results/2026-12-14-p8/README.md)记录完整的 ARM64 对照及 Linux 失败前的内部三轮，包含旧版 Pipeline 精度不足的原始样本。

- 使用 `0216f4a` 同时启动[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49241556080)与 [Linux 候选版计时](https://github.com/zihaomu/cvh/actions/runs/49241549591)。前一版本的 GCC 消毒器作业被新 CI 取代。ARM64 使用同一提交与 `5aded64` 重新测量。

- `0216f4a` 从归档移位安装、直接包含和按远程完整提交 FetchContent 各 3/3。`cvh-0.1.0-0216f4aed61a.tar.gz` 的 SHA-256 为 `1c06f21ba8586e44c7bd8e8322edc17cca7ed6057ca56986114c3f18344d0024`。示例采用精确版本 `find_package(cvh 0.1.0 EXACT)`，与 `VERSION.txt`、CMake 包和未发布变更说明一致。

- `0216f4a` 实测 AppleClang ARM64 24/24，Linux Clang C++20 和 Windows MSVC C++17 各 25/25，安装示例各 3/3。GEMM 详细 XML 显示 macOS NEON 6/6，Linux AVX2 和 Windows `/arch:AVX2` 均为 5 通过、2 个 NEON 专项跳过。Windows 默认配置为 2 通过、5 跳过。Linux 独立上游 ON、OFF 各 3/3。本地 ARM64 Release ON 29/29，OFF 23/23，ASan/UBSan 24/24。

- `0216f4a` 本地转译 x86-64 6/6。GCC Header-only UI 25/25，Core 218、Imgproc 211，机读清单验证通过。ARM64 的 Auto、UI、Scalar 各完成 370 行，含 1 行上游缺少对应接口的 BGR→NV12。

- 候选 `0216f4a` ARM64 三轮内部对照 716 Core / 204 Imgproc，三轮均超过 8% 的分别为 3 / 0。3 行均为 reshape 44 ns → 50 ns。C4 0.75 倍 0.421594 ms → 0.320267 ms。Pipeline 144 行中 43 行 CV 超过 3%，仅 PF6 streaming 通过单项门槛，原始 CSV 重放的汇总表和报告逐字节相符。模型输入示例编译加链接中位数 ON 1.10 s、OFF 0.95 s，峰值 RSS 2,949,120 / 2,916,352 字节，预制表 4,704 字节、临时工作区为零。

- `0216f4a` [主 CI 六项通过](https://github.com/zihaomu/cvh/actions/runs/49241556080)，GCC x86-64-v3 25/25，Linux ASan/UBSan Core、Imgproc、Imgcodecs、GEMM ISA 和 AVX2 冒烟均通过。独立头文件与安装合同 15/15。Linux 全量 Auto、UI、Scalar 均通过原始 GEMM 门槛。10 项 Auto GEMM 全部实测 AVX2。

- 双平台各跑三轮 716 项 Core 与 204 项 Imgproc 内部对照。Linux EPYC 7763 三轮均超 8% 的为 32 项 Core 和 5 项 Imgproc，包含 21 项 U8 Normalize、4 项 Resize。Auto 的 OpenCV/cvh 耗时比几何均值为 ARM64 0.8455、Linux 0.7154。Linux Pipeline 144 行中 1 行 CV 超限，PF5 hot 和 streaming 通过，其余未过。两平台汇总均从归档原始样本重放并比对一致。Linux 消毒器作业跳过 2 项 NEON 专用 GEMM 和 1 项可选 HDR 样本，没有隐藏跳过项。

- 截止本次交付，[发布清单](cvh-v0.1-release-readiness-and-next-stage-plan.md)保留 4 个未完成项，涉及版本与标签、公开归档、正式版本性能证据及未解释的性能回退。候选阶段不作发布或整体加速声明。

## 8. P8.4 后续性能回退复查

以 `293339f` 的清洁工作区开始，产品与 `0216f4a` 相同。复用独立分支和原有 P8
验收条件，暂不发布。按首次评审前的同一基线 `5aded64` 测量，保留每轮 8% 回退线、
全部案例与校验和。只比较同机、相同输入和采样配置的 Release 结果。

| 批次 | 状态 | 验收依据 |
| --- | --- | --- |
| R1 Core U8 Normalize | 通过差分，双平台 40 项 U8 均未超限 | 区分归约和写回开销，核对 U8 输出、掩码、原地与 ROI 行距 |
| R2 F32 Resize | 通过差分，双平台首组三轮未超限，反序复测有波动 | Nearest 与 NearestExact 的映射、尾部和非连续输入，保持原始尺寸语义 |
| R3 Mat 视图 | 通过，双平台均无连续三轮超限的 reshape | 降低 reshape 冗余开销，保留所有权、父图范围与异常约定 |
| R4 集成复测 | 集成验证完成，逐轮性能门槛未通过 | 原冻结门槛下三轮 Core、Imgproc，三平台 CI，逐项记录剩余风险 |

执行记录

- 复核上轮 ARM64 三项 reshape 和 Linux 32 项 Core、5 项 Imgproc 的重复回退。先处理 21 行 U8 Normalize，再复核几何和视图。Pipeline 的模型输入归一化保持现有 Exact 约定。
- R1 的 1920×1080 U8C3 L1 范数耗时 0.124023 ms，完整归一化 43.893548 ms。写回阶段逐标量判断类型和舍入。原实现另有 0.5 输出 1、反向 MinMax 端点错误。增加固定种子上游逐字节测试，复现后修复，优化开启的首次复测通过。
- R2 普通 Nearest 每行逐点重复比例判定与除法，Exact 每像素循环复制通道。复用横向映射，按固定像素字节数复制。F32 C1/C2/C3/C4 的 ROI、显式与隐式尺寸、普通与 Exact 共 64 项逐字节差分在修改前后均通过。
- R3 去除 reshape 在设置最终尺寸前复制原始布局、增加再释放父图引用的过程。原有测试三组 28/28。复用内部 reshape 用例 20,000 次、15 样本、三对 AB/BA/AB，七行中位耗时比 0216f4a 降低 2–8 ns，所有校验和一致。R4 先处理上轮另两项 Imgproc 回退，再进行集成测量。
- R4 在三通道 0.75 倍缩放中核对实际 Q11 横向位置和权重，满足 4→3 周期时复用三个固定插值，保留非周期路径。pyrDown 的内部五点窗口免去边界映射。ARM64、转译 x86-64 专项各 30/30，ARM64 上游 39/39。转译诊断中 F32 C1 Nearest 0.176014 → 0.038750 ms，U8 C3 Linear 0.595014 → 0.387861 ms，金字塔预计算 0.006528 → 0.000611 ms，完整 Imgproc stable 校验和一致。转译数据只用于诊断。
- 候选 `554e825` 对应[主 CI](https://github.com/zihaomu/cvh/actions/runs/49263945906)及[原生 Linux 计时](https://github.com/zihaomu/cvh/actions/runs/49263939108)。与 ARM64 同样比较 `5aded64`，按 AB、BA、AB 计时。
- `554e825` 本地 ARM64 的 Release ON 29/29、OFF 23/23。移位安装、直接包含、按完整提交从远程 FetchContent 各 3/3。`cvh-0.1.0-554e825643dd.tar.gz` 的 SHA-256 为 `8081a4388e46baa55a775d79795c5b9208b611c4bab55ca7613620a74e2ab172`。
- ARM64 ASan/UBSan 24/24，独立头文件、ODR 和安装消费 15/15，转译 x86-64 专项 6/6。ARM64 Auto、UI、Scalar 各 369 个可比用例，另保留 BGR→NV12 无单接口参照的记录。Auto 的 47 项实测 NEON 含 10 项 GEMM。
- Apple M5 的 3 项旧 reshape 回退均未再连续超限，三项候选中位耗时均为 40 ns。1920×1080 U8 C3 单线程 L1 归一化 11.552735 → 2.008412 ms。新出现的重复回退为 Core 6 项、Imgproc 1 项。保留全部原始判定，复用相同的两组二进制，按 BA、AB、BA 对所有用例再测三轮。
- ARM64 追加反序 3 轮，全部校验和与首组相同。6 轮均超限的有 3 个小图 Norm、1 个 Transform、1 个 Reduce，Imgproc 为 0。F32 C3 Exact Nearest 在反序组有 3 次超限，增加 `0216f4a` 对 `554e825` 的同机直接对照，区分本轮变化与历史差异。
- 主 CI 六项全部通过。macOS 24/24，Linux Clang 和 Windows MSVC 各 25/25，三平台安装示例各 3/3，Linux 上游 ON/OFF 各 3/3。GCC Header-only UI 和 x86-64-v3 各 25/25，Core 220、Imgproc 213。GEMM ISA 在 macOS 6/6，Linux 与 Windows AVX2 均为 5 通过、2 个 NEON 专项跳过，Windows 默认 2 通过、5 跳过。Linux 消毒器另跳过可选 HDR 文件。
- 与 `0216f4a` 直接对照，ARM64 的 40 项 U8 Normalize、6 项 F32 最近邻和 7 项 reshape 均未超限，920 项校验和一致。5 项按列最大值连续变慢。隔离实验将 U8 极值的行距读取移出内层循环，1920×1080 C3 从 1.289844 降到 0.252123 ms，但逐元素 MAX 的两项配对比为 1.212、1.252，三轮均超限。保留失败数据，未将该实验纳入产品。
- Linux EPYC 7763 原生复测完成。上轮 37 行连续超限中 36 行本轮未再连续超限。原 21 行 U8 Normalize、4 行 Resize 和 1 行金字塔预计算均三轮未超限。1920×1080 U8 C3 单线程 L1 归一化 39.891408 → 2.504646 ms，640×480 F32 C1 0.75 倍 Nearest 0.352290 → 0.075241 ms，Exact 0.171328 → 0.072531 ms。上轮 4 行 reshape 有 1 行单轮超限。
- [双平台英文报告](../benchmark/opencv_compare/results/2026-12-14-p8-recovery/README.md)及 CSV、元数据已归档。两平台各 920 项内部校验和与 `0216f4a` 一致。Auto 的 OpenCV/cvh 时间比几何均值为 Apple M5 0.8456、Linux 0.7213。Linux 10 项 GEMM 全部实测 AVX2。Pipeline 的 144 行中 CV 超过 3% 的各为 20、4 行，两平台原始数据重放的 CSV 和报告均逐字节一致。
- 后续优先复现 [Linux](../benchmark/opencv_compare/results/2026-12-14-p8-recovery/linux-x86-64/recurring-cases.csv) 的 F32 hconcat、F32 Linear 和小图密集 findNonZero。后者为上轮持续项。[Apple M5](../benchmark/opencv_compare/results/2026-12-14-p8-recovery/apple-m5/recurring-cases.csv) 首组仍有 6 行 Core、1 行 Imgproc 连续超限，先隔离按列最大值和逐元素 MAX 的编译布局影响，再复核小图 Norm、Transform、形态学梯度及反序测量里的 F32 C3 Exact。发布清单保留 4 个未完成项。

## 9. P8.4 剩余热点复查

从独立分支 `86860c6` 启动，产品与 `554e825` 一致。按上次报告的用例标识复核
Apple M5 七行和 Linux 三行。继续使用 `5aded64`、每轮 8% 门槛和完整校验和。
用同机三轮稳定样本对照，把本轮新增、持续和单轮超限分别保留。暂不发布。

| 批次 | 状态 | 验收依据 |
| --- | --- | --- |
| R5 Core | 原目标均未连续超限，Linux 另有 3 项待查 | 按列极值、小图范数、Transform、findNonZero 和 hconcat，复核逐元素 MAX |
| R6 Imgproc | 原目标均未连续超限，上游通过，Apple 波动大 | F32 Linear、F32 C3 Exact、形态学梯度，核对 ROI、尾部和上游结果 |
| R7 集成验收 | 三平台和接入通过，性能归档已验证，性能门槛未通过 | ON/OFF、消毒器、头文件、平台 CI、双平台性能归档与接入预检 |

执行记录

- 逐项核对上次的 10 行。上轮单独缓存行距的实验出现两行 F32 MAX 回退，本轮同时检查其标量热路径。
- R5 核对按列极值反复取行距、F32 元素运算的逐通道循环、密集坐标的逐点追加。R6 检查梯度写回对非连续输出的处理，先验证行间哨兵。
- 修复前，7 行宽 1 的 U8 梯度将首行 ROI 右侧哨兵由 173 改为 62。梯度、顶帽、黑帽的非连续上游对照失败，F32 Linear 的 32 组有 24 组超出 1e-5。修复后两项新增覆盖与原始对照均通过。启动在 Apple M5 上与 `554e825` 的相同输入和采样配置三轮对照。
- 第一版对 `554e825` 三轮直接对照，目标 10 项没有连续超限。F32 MAX 两行候选与基线的配对中位比为 0.243 和 0.255。但 35 行 Normalize 连续超限，U8 C3 L1 1920×1080 由 2.002829 变为 3.270890 ms。保留诊断数据，第一版不提交。复查只产生 0 或 1 的 U8 映射及密集坐标优化的适用类型。
- 第二版用相同浮点转换定位 0/1 分界，掩码与其他范围保持原有路径。新增 U8 全值域原地及上游测试，逐项复现 640×480 三种 F32 Linear 基准输入。专项 18/18，Imgproc 28/28、上游 40/40。直接对照 Core 716 行校验和一致，L1、L2、Inf 明显改善。负载较高时三轮 Core 单次超限 352、173、453 项，保留数据，仅作诊断。
- 候选 `3b13076` 对应[主 CI](https://github.com/zihaomu/cvh/actions/runs/49276892747)与 [Linux 原生复测](https://github.com/zihaomu/cvh/actions/runs/49276887057)。采用相同的 Release、单线程、AB/BA/AB 顺序与历史基线。
- `3b13076` 的源码包移位安装、直接包含和远程 FetchContent 各 3/3 通过。`cvh-0.1.0-3b130765e231.tar.gz` 的 SHA-256 为 `e568a9d2672159f83526a0e09807849121fbdd4181589e62f7e0fbdd76219be5`。
- `3b13076` Linux 的 PipelinePropertyTest 检出顺序调用 F32 Resize 与预制权重的差异，误差 1.52587890625e-5 超出原有 1e-5。保留原测试和阈值，核对 F32 输入阶段的采样坐标与运算顺序。
- 本地重现第 24、26、37、58 条随机链差异。让独立 Resize 与 Pipeline 的 F32 图像阶段共享半像素坐标和加权运算。保留 U8 输入阶段、Exact 除法以及原有 64 条链，新增先归一化再缩放的宽图用例。优化 ON、OFF、转译 x86-64 的 Pipeline 与零分配检查各 2/2，Imgproc 专项 28/28，上游 40/40。`3b13076` 的计时作业由新提交取代。
- 新候选 `bb1364a` 运行[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49278427470)和 [Linux 计时](https://github.com/zihaomu/cvh/actions/runs/49278414356)，本地复用相同缓存重新编译。
- `bb1364a` 移位安装、直接包含、远程固定版本 FetchContent 各 3/3 通过，源码归档 `cvh-0.1.0-bb1364a4573d.tar.gz` 的 SHA-256 为 `a164f210cdf2c74146664c288f876d04a0497da1bf888c1fc6d831c3db49c974`。
- `bb1364a` 本地 Release ON 29/29、OFF 23/23、ASan/UBSan 24/24、转译 x86-64 6/6、独立头文件、ODR 和安装测试 15/15。此前失败的 Linux 上游和 Clang 作业均通过。
- Apple M5 原 7 项热点均未超过 8%，按列求最大值 1920×1080 C3 从 1.244425 降到 0.280471 ms。但三轮 Core 各有 52、102、453 行超限，Imgproc 分别 6、44、25 行。Pipeline 120/144 行 CV 超限。保留每轮数据，沿用二进制追加 BA/AB/BA 及完整三轮 Pipeline。
- Apple M5 按 BA/AB/BA 重跑，七行热点 6 轮均在原门槛内。全部 920 行中没有 6 轮均超限的用例，findContours 与 pyrUp 各有 5 轮超限，F32 C3 Exact 1 轮。Pipeline 同一二进制的追加三轮为 140/144 行 CV 超限。两组均无通过的性能谓词，均可逐字节重放。
- `bb1364a` 原 Linux 三项均未连续超限。findNonZero 0.002313 → 0.000847 ms，F32 Linear 0.805257 → 0.245218 ms，hconcat 0.579197 → 0.670480 ms 且两轮超限。新增 23 行 Core 连续超限包含 15 行 U8 Norm、1 行 F32 C3→C4 Transform。1920×1080 C3 L2 比基线慢 46.4%，Transform 慢 24.8%。限制双累加和定宽仿射特化到 ARM64，让 x86 回到原路径。
- `bb1364a` 的 6 项主 CI 均通过。[首轮性能报告](../benchmark/opencv_compare/results/2026-12-14-p8-residual/README.md)记录原 10 项与新增退化。Linux 的 F32 Linear 及密集 findNonZero 均未超限。两平台与 `554e825` 的校验和差异均为 3 个 F32 Linear 输入，均在上游逐一验过。保留失败候选的全部数据，架构限定版重新接受同一套门槛。
- 回退后，ARM64 和转译 x86-64 各有 38 个归约和 Transform 专项通过，两个完整 Core 模块也通过。x86 使用原先的单累加、通用通道处理及完整行描述。
- `8bcf50b` 同步启动[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49286438101)与[原生 Linux 计时](https://github.com/zihaomu/cvh/actions/runs/49286431997)，ARM64 独立工作区同步至这一提交。
- `8bcf50b` 直接包含、移位安装及远程 FetchContent 各 3/3。`cvh-0.1.0-8bcf50bb11a2.tar.gz` SHA-256 为 `7b3e879b4e0d2506c711529193b95625f1dfa1b2e9f9180a49f99ba76f9aa8e7`。
- `8bcf50b` 本地 ARM64 优化 ON 29/29、OFF 23/23、ASan/UBSan 24/24，转译 x86-64 专项 6/6，头文件、ODR 和安装消费 15/15。
- `8bcf50b` 的 Apple 首组三轮，七项中仅梯度超限一次。Core 超限 202、159、159 行，Imgproc 为 84、122、82 行，重复三轮的分别为 8、14 行。两套候选的 Imgproc 二进制 SHA-256 相同，重用 `8bcf50b` 的二进制追加 BA/AB/BA，检查波动。
- `8bcf50b` 的 6 个主 CI 作业通过。核对 22 份 XML，Linux GCC、Clang 与 Windows 各 25/25，macOS 24/24，三平台安装示例各 3/3，上游优化 ON、OFF 各 3/3。Linux 消毒器 Core 221/221、Imgproc 215/215，跳过可选 HDR 与两项架构相关 GEMM。Windows 默认与 AVX2 版本分别通过 2 和 5 项适用 GEMM，macOS 通过 6 项。
- Apple 追加三轮逆序运行后，原七项中的 L1、Inf、梯度各 1/6 超限，其余四项 0/6。两个逐元素 F32 MAX 与 F32 C3 最近邻 Exact 均 0/6。全量 920 项中没有六轮均超限的用例，但 31 项 Core 和 6 项 Imgproc 有五轮超限。复测保留所有逐轮失败。
- 原生 Linux 作业改由 Intel Xeon Platinum 8573C 执行。对同机 `5aded64`，原 3 项与 x86 回退相关 16 项均 0/3 超限，后者配对中位比为 0.9902–1.0061。原 AMD EPYC 7763 上的回退效果仍需同型号复核。Core 超限 20、32、21 行，逐元素 MIN、Mat 释放再创建、插入通道连续三轮超限。Imgproc 超限 3、1、1 行，无连续三轮超限。
- `8bcf50b` 每个平台的 920 项内部校验和均与 `bb1364a` 一致。重放 18 份内部摘要，超限判定完全一致，仅 Linux 第二轮 Core 几何均值在 macOS 重算时相差一个最小浮点间隔。两平台 Pipeline 聚合表及报告逐字节一致。Auto、强制 UI、强制 Scalar 各 369 项有效，BGR 到 NV12 单调用缺失另记。Apple 的 144 行 Pipeline 有 138 行 CV 超限，Linux 有 1 行。只有 Linux PF5 流式通过完整性能判定。

### 本轮结论与后续顺序

[双平台报告](../benchmark/opencv_compare/results/2026-12-14-p8-dispatch/README.md)保留每轮结果、校验和与执行环境。
原十项中九项在主测的三轮均达标，Apple 形态学梯度超限一次。上游数值阈值、8% 逐轮门槛
与 Pipeline 稳定性门槛保持不变。发布清单仍有四项未勾选，包括重要热点回退、正式版本报告、
版本与标签一致性及公开归档校验。

1. Linux 先看 640×480 C3 插入通道（配对中位比 1.101），再确认 32×32 逐元素 MIN（1.165）
   及释放再创建（1.104）。后两项每次耗时不足 0.2 微秒。按同一基线在 AMD EPYC 7763 补测 Norm 和 Transform。
2. Apple 在低负载条件下重测[六轮对照表](../benchmark/opencv_compare/results/2026-12-14-p8-dispatch/apple-m5/reverse-order.csv)
   中 `total_crossings=5` 的 37 项，同时核验 Pipeline 稳定性。优先检查 640×480 C3 均值与标准差、
   差值无穷范数和按行求平均。
3. 在复现之前保留本轮数据，不把跨 CPU 变化直接归因于代码。发布仍按第 5 节暂缓。

## 10. P8.4 低负载与跨主机复查

从独立分支 `dff688a` 启动，产品为 `8bcf50b`。以 `5aded64` 为基线，保留 8% 逐轮门槛、
全部用例和校验和。只解释同机配对数据。P9 仍按第 6 节评估，暂不发布。

| 批次 | 状态 | 验收依据 |
| --- | --- | --- |
| R8 Linux | 复测完成，插入通道和小图 MIN 各 9/9 达标，创建仍有 5/9 超限 | 核对插入通道、小图 MIN、释放再创建路径，按实际 CPU 对照 16 项回退与全部数据 |
| R9 Apple M5 | 完成六轮、直接对照和单独行距试验，创建及轮廓仍超限 | 核验原二进制摘要，记录负载，重跑全套 AB/BA 及三轮 Pipeline，跟踪 37 项与 3% CV |
| R10 结论与验收 | 完成归档与重放，保留四项发布条件待验收 | 保留原始数据与重放结果，区分可复现问题和未证实原因，更新发布清单和后续顺序 |

执行记录

- 原两个版本的四个内部基准程序和 Pipeline 可执行文件 SHA-256 均与上次一致。Apple M5 启动前 15 分钟平均负载约 1.7，未见热警告。
- [Linux 复测](https://github.com/zihaomu/cvh/actions/runs/49438659058)使用 `ddbd529`，仅改计时入口、工作流与文档。新增 `--internal-only` 复用原有完整三轮，两个运行机各自编译和配对，不链接 OpenCV。CPU 型号以各自环境记录为准。
- M5 前三轮 Core 超限 111、82、53 项，Imgproc 超限 3、6、8 项。原 37 项中 20 项未超限、15 项超限一次、2 项超限两次。另有 Mat 转换、标量减矩阵、矩阵除法、F32 BGR 转 RGB 和轮廓查找三轮均超限，等待逆序结果。
- M5 逆序三轮 Core 超限 53、45、52 项，Imgproc 为 7、6、23 项。原 37 项按六轮超限次数 0 到 4 依次有 19、14、2、1、1 项。全部 920 项的校验和与调度和上轮一致。U8 转 F32、F32 BGR 转 RGB、查找轮廓另有各一项连续六轮超限。同程序相邻配对的耗时差超过 8% 的占比从 4197/5520 降到 747/5518，另两对有零计时，保留原数据。
- M5 复用相同二进制，内部计时 61 个采样窗口的 CPU 空闲率中位数为 78%，Pipeline 9 个窗口为 71%。Pipeline 三轮的 144 行中 39 行 CV 高于 3%，上轮为 138 行。PF4 流式、PF5 热缓存、PF6 两种缓存模式通过完整单项门槛。聚合 CSV 和报告逐字节重放一致。
- 原生 Linux 复测分配到 Xeon 8573C 和 EPYC 7763。640×480 U8 C3 插入通道分别 3/3、0/3 超限，配对中位比 1.087 和 1.021。32×32 U8 MIN 为 1/3、0/3，1920×1080 C3 释放再创建为 0/3、2/3。16 项架构回退在两台机器上均未连续三轮超限。两机各有 6 项 Core 连续超限，Imgproc 均无。
- [原版复测报告](../benchmark/opencv_compare/results/2026-12-15-p8-variance/README.md)和两台 Linux 的全量数据已核对。24 份摘要的逐轮结论全部可重放。复核发现 C3 插入在向量循环中用动态下标覆盖临时数组，MIN 形状判断反复构造向量，Mat 重新分配时重复清理行距和父图元数据。优先验证消除这些开销的效果，保留标量路径与全部门槛。
- C3 UI 插入在每行开始选择固定通道，保留 C4、标量和尾部。MIN 复用非空 Mat 的尺寸比较，二维创建在释放后只初始化两个有效行距。新测试覆盖 C3 三个位置、奇数行距、非对齐、尾部、强制调度、父图字节、多维尺寸不符和重新创建。ARM64 专项 25/25 及 Core 模块通过，优化开关两种配置的上游对照各 41/41。
- `a3b06a7` 对应[双机 Linux](https://github.com/zihaomu/cvh/actions/runs/49442473479)与[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49442478147)。源码包直接包含、移位安装各 3/3，独立重打包与 SHA-256 复核一致。`cvh-0.1.0-a3b06a7f7653.tar.gz` 的摘要为 `e601bf10a423031f60b52c62175d7dc5c790178fa7039cabd0a4a8ea7998ca99`。
- `a3b06a7` 转译 x86-64 专项 25/25 及完整 Core 模块通过。关闭优化的专项为 18 项通过、7 项 UI 专用检查跳过，Core 模块通过。远程固定提交 FetchContent 3/3。
- `a3b06a7` 本地 Release ON 29/29、OFF 23/23，ASan/UBSan 24/24，转译 x86-64 6/6，独立头文件、ODR 和安装合同 15/15。远程 Windows、macOS、Ubuntu Clang、上游与标量作业通过。
- 双机候选分配到 EPYC 9V74 和 EPYC 7763。两台机器上的通道插入和小图 MIN 各 0/3 超限，释放再创建分别 2/3 和 1/3，绝对差均为 5 ns。16 项回退在两机各 48 对中均未超限。9V74 没有改动前同型号数据。启动 [Linux 全量测量](https://github.com/zihaomu/cvh/actions/runs/49445777998)，继续核验机型、上游三种模式与 Pipeline。
- `a3b06a7` Apple 三轮通道插入与小图矩阵 MIN 未超限，配对中位比 0.610、0.572。旧 37 项中没有连续三轮超限的用例。1920×1080 C3 交替形状创建、标量 MIN 和轮廓查找各有一项三轮回退。复用改动前后二进制，分开记录逆序三轮和 `8bcf50b` 到 `a3b06a7` 的直接三轮。
- 6 个主 CI 作业通过，复查 22 份 XML。GCC Release、Clang 和 MSVC 各 25/25，macOS 24/24，三平台安装示例各 3/3，优化开关上游对照各 3/3，消毒器 Core 223/223、Imgproc 215/215，按原预期跳过 HDR 和 2 项架构相关 GEMM。追加计时中临时 zsh 变量 `path` 与 PATH 关联导致首对在单侧完成后中断。更名后从头重跑，保留单侧 CSV，不计入配对。
- M5 第六轮 Core 的两个程序启动时供电分别为电池和外接电源，因此保留该轮并单列。三轮直接对照 `8bcf50b` 均为外接电源。C3 插入和小图 MIN 配对中位比分别 0.562 和 0.603，释放再创建 0.910 且 1 次超限。两组 F32 C1 的矩阵对标量 MIN 却 3/3 超限，640×480 为 0.220302 → 0.249783 ms，1920×1080 为 1.583775 → 1.785625 ms。第一候选不作为最终版本。检查单通道时仍在每个像素执行动态通道循环的开销。
- 在保留原运算及参数顺序的情况下让 F32 C1 每行复用一个标量。33 个专项、完整 Core、优化开关上游对照各 42/42 通过。新增原地非连续输入、越界哨兵、NaN 和正负零检查。手动测量按模式与提交分组，保留上一候选正在运行的完整对照。
- 单通道修正的本地三轮 Core 诊断以 `8bcf50b` 为参照。两个 F32 标量 MIN 的配对比降至 0.109 和 0.117，716 项校验和一致。但三轮分别有 445、27、78 项超限，13 项连续超限，包括按行取最大值和稀疏查找。此次探测保留作诊断，按正式基线复验且不降低阈值。
- `4e86ab1` 已推送至独立分支。源码归档 `cvh-0.1.0-4e86ab19535f.tar.gz` 的 SHA-256 为 `12953b305061712c5481cb2720ec8280cb7e2af8226594bdab7a16c3a231a082`，独立重建一致。移位安装、直接包含、按远程完整提交 FetchContent 各 3/3。已启动[主 CI](https://github.com/zihaomu/cvh/actions/runs/49448463715)、[双机复测](https://github.com/zihaomu/cvh/actions/runs/49448468052)与[完整 Linux 测量](https://github.com/zihaomu/cvh/actions/runs/49448459190)。
- `4e86ab1` 本地 Release ON 29/29、OFF 23/23、ASan/UBSan 24/24、转译 x86-64 6/6、独立头文件、安装和 ODR 15/15。双机 9V74 和 8573C 的通道插入配对中位比为 0.805、0.745，小图 MIN 为 0.578、0.609，均 0/3 超限。释放再创建分别 48 → 50 ns（0/3）和 55 → 63 ns（3/3）。`a3b06a7` 完整 Linux 运行在 8573C，释放再创建 58 → 67 ns（3/3）。两轮 Xeon 仍存在此问题。
- 正式基线 `5aded64` 早于父图 ROI 信息管理的正确性修复。为区分前期成本与本轮增量，Linux 补做 `8bcf50b` 对当前产品的同机全量 AB、BA、AB 对照。只为内部复测开放固定前序提交选择，正式候选仍固定对照 `5aded64`。
- M5 `4e86ab1` 主测 Core 超限 21、34、95 项，Imgproc 8、21、1 项，只有 1920×1080 C3 释放再创建和轮廓查找三轮均超限。两组 F32 标量 MIN 配对中位比为 0.110、0.110。Pipeline 25/144 行 CV 超过 3%，PF2、PF6 的热缓存与流式、PF4 流式通过单项判定。三轮聚合表和报告逐字节重放一致。
- `4e86ab1` 完整 [Linux 作业](https://github.com/zihaomu/cvh/actions/runs/49448459190) 分配到 Xeon 6975P-C。插入通道、小图 MIN 分别 0.827、0.639，创建 48 → 52 ns（2/3）。稀疏 findNonZero 与另一项单通道创建 3/3 超限。三轮 Pipeline 的 144 行中 5 行 CV 超限，PF5 热缓存和流式、PF6 流式通过。Linux 两个补测与主测的 CPU 不同，绝对时间只在同机比较。
- [主 CI](https://github.com/zihaomu/cvh/actions/runs/49448463715) 六个作业成功。复核 22 份 XML，GCC、Clang、Windows 各 25/25，macOS 24/24，安装示例三平台各 3/3，上游优化开关各 3/3。消毒器 Core 223/223、Imgproc 215/215，保留两项 NEON 专用检查和可选 HDR 样本的预期跳过。`f1d1760` 只调整内部诊断工作流和文档，[Linux 直接对照](https://github.com/zihaomu/cvh/actions/runs/49451351417)使用与 `4e86ab1` 相同的产品和基准。
- `4e86ab1` M5 全程外接电源，主测与追加计时 CPU 空闲率中位数 77%、78%。原 37 项的六轮超限次数从 0 到 4 分别为 16、12、6、2、1。共 920 项中释放再创建与轮廓查找对 `5aded64` 六轮均超限，对 `8bcf50b` 分别为 1/3、0/3。直接对照的另两项 32×32 convertScaleAbs 和 1080p F32 部分掩码复制连续超限。只替换 `mat_impl.hpp` 的 21 项创建诊断重用现有用例，20,000 次、15 个样本、正反各三对，C3 释放再创建 99 → 73.5 ns（0/6），交替形状 84 → 90 ns（4/6）。该试验无法代替全量门槛。
- Linux `8bcf50b` 到 `f1d1760` 的直接对照中，9V74 与 8573C 的三个目标配对中位比分别为 0.805、0.503、0.981 和 0.751、0.560、0.986。释放再创建 0/3、1/3 超限，没有稳定的净收益，不能据此关闭旧基线回退。两台机器各 920 项校验和一致。EPYC 有两项 patchNaNs、一项 U8 标量除法，Xeon 有十项按行归约在三轮均超限。
- [首版](../benchmark/opencv_compare/results/2026-12-15-p8-core/README.md)与[单通道修正版](../benchmark/opencv_compare/results/2026-12-15-p8-f32/README.md)分别重放 36、57 份摘要，门槛判定一致。两版分别有 4 个 Linux 几何均值在 macOS 重算时相差一个最小浮点间隔，保留原值。四份 Pipeline 聚合 CSV 及报告均逐字节一致。每台机器的 920 项相对改动前对应侧的校验和与调度一致，与 `5aded64` 的历史差异保留在表内。

### 本轮结论与下一步

1. 保留通道插入、小图 MIN 和 F32 单通道修正。Linux 三个主测环境的通道插入配对耗时比为
   0.745–0.827，小图 MIN 为 0.578–0.639。M5 的 F32 单通道标量 MIN 相对 `8bcf50b`
   两种尺寸均约 0.11。按机型、调用方式和轮次解读，不外推到全库。
2. 创建和释放仍列为未解决。原始基线、直接对照和单独行距实验回答不同问题。
   只换二维行距代码时，M5 目标调用六对均达标，交替形状仍有成本。因此保留该实现继续核对。
   下一轮优先用原生 Linux 同机单变量对照，分开测量固定尺寸释放再创建、交替形状和同尺寸复用。
   不能通过省略 ROI 状态清理或更改公开接口降低开销。
3. Apple 同程序重复计时的超限比例从 76.0% 降到 13.5%，证明实际有运行条件波动。
   低负载仍有轮廓查找连续超限。优先对照 M5 的 F32 掩码复制、轮廓查找，Xeon 的按行归约
   及 EPYC 的 patchNaNs。按原 8% 逐轮门槛保留所有记录，不据单次探测认定根因。
4. [发布清单](cvh-v0.1-release-readiness-and-next-stage-plan.md)保留四项未完成。按授权暂不发布。
   P9 尚未启动。待处理上述可复现问题后，按第 6 节从一条真实模型输入链和一台 ARM Linux 设备开始。

## 11. P8.4 创建、归约与图像热点

从独立分支 `401ce9c` 启动，产品为 `4e86ab1`。正式性能基线继续使用 `5aded64`。
与本轮改动前的直接对照单列。逐轮保留 8% 门槛和全量校验和，不跨 CPU 汇总耗时。

| 批次 | 状态 | 验收依据 |
| --- | --- | --- |
| R11 Mat 创建 | 完成。同一台 Xeon 三项通过，M5 交替形状未稳定达标 | 原生 Linux 同机单变量对照，固定尺寸释放再创建、交替形状和复用，含自定义分配及 ROI 正确性 |
| R12 归约与复制 | 完成。双平台主测目标均达标，M5 反序有一次 C3 平方和超限 | U8 按行归约、F32 掩码复制和 patchNaNs，核对上游、调度、尾部与步长 |
| R13 轮廓查找 | 完成。M5 正反序、直接对照及 Linux 主测均达标 | M5 双基线复测，校验轮廓顺序、孔洞、边缘、偏移与源图完整性 |
| R14 综合验收 | 验收完成，正确性通过，整体性能未过门槛 | 优化开关、消毒器、头文件、三平台 CI、接入验证、双平台三轮与报告重放 |

执行记录

- 复核上轮三机数据和六轮 M5 记录。保留原计划的正确性和性能阈值，按调用方式区分 Mat 成本。
- 标准分配器构造尚未共享的 MatData 后又执行原子加一。仅当实际分配器为标准单例时初始化首个引用。自定义分配器可借出他人持有的标准存储，需要继续执行原子加一。增加同形状复用、ROI、交替创建及共享存储计数回归。
- 全架构版本通过 14 项专项与 ARM64 Core。M5 单变量 21 行，各 20,000 次、15 样本、正反共六对，C3 1080p 交替形状 83.5 → 103.5 ns（6/6 超限），释放再创建 89 → 112.5 ns（5/6）。撤回 ARM 变更，保留原有首引用逻辑。x86-64 的原子指令开销需原生单变量验证。
- 转译 x86-64 的 14 个专项和完整 Core 通过。仅对 x86-64 的内置分配器启用首次引用直接初始化，其余平台完全复用原路径。Linux 两个独立运行机以 `401ce9c` 对照。
- [单变量 Linux 复测](https://github.com/zihaomu/cvh/actions/runs/49490447333)已启动。U8 按行归约每个向量块都转为 long double 或提取极值，F32 掩码复制对选中像素逐一动态 memcpy，patchNaNs 每两个向量检测一次。轮廓标签范围为 −127 到 127，原工作区用 int 且逐个访问连续背景。先验证原有差分和扩展场景。
- ON 和 OFF 上游各 44/44。新增 16、35、67、1921 列 U8 C1/C3 归约、F32 掩码和 NaN；轮廓覆盖 1 至 320 列、非零偏移、边界、孔洞、超过 127 个标签、两种检索和近似模式。逐字节检查父图。
- ARM64 初测相对 `4e86ab1`，25 项专项及完整 Core、Imgproc 通过，920 项校验和相同。两行 F32 掩码复制从 Scalar 转为 OpenCV UI，配对中位比分别为 0.117–0.121；patchNaNs 为 0.644–0.691，轮廓为 0.718。U8 行和及平均 60 对中 4 对超限，C3 行极值 24 对均达标。初测 Core 有 7 项连续超限，其中 6 项为 32×32，另一项是 640×480 C3 平方和默认线程，固定单线程同一项未连续超限。保留数据并在清洁提交复查。
- 关闭优化的 ARM64 专项 20 项通过，5 项仅限 UI 的 Math 检查跳过。转译 x86-64 专项 25/25。两种配置的完整 Core 与 Imgproc 测试均通过。
- `9c643e1` 的两个 Linux 运行机均为 EPYC 9V74。与 `401ce9c` 同机对照，1080p C3 释放再创建分别为 53 → 51 ns、52 → 51 ns，交替形状 52 → 51 ns、51 → 50 ns，原尺寸复用 15 → 16 ns、15 → 15 ns，18 对均达标。两台机器的 patchNaNs 均有两项三轮回退，当前候选还需复查。920 项校验和与调度在两机均一致。
- `57a4df8` 对应[主 CI](https://github.com/zihaomu/cvh/actions/runs/49492910620)、[两机直接计时](https://github.com/zihaomu/cvh/actions/runs/49492916033)和[Linux 完整测量](https://github.com/zihaomu/cvh/actions/runs/49492906076)。独立 M5 工作区已切换至同一提交。本地 Release ON 29/29、OFF 23/23。
- `57a4df8` 的归档直接包含、移位安装和固定远程提交 FetchContent 各 3/3。`cvh-0.1.0-57a4df820789.tar.gz` 的 SHA-256 为 `43b91f7171bb51b803a0054a80d3d05fe62a21fe69c6fee0a2c8fbf73f1bf0ee`，独立重建一致。
- 本地 ASan/UBSan 24/24、转译 x86-64 6/6，头文件、ODR、安装消费 15/15。全部编译与测试结束后，在独立工作区按正式参数启动 M5 测量。
- M5 相对 `5aded64` 的 Core 超限 45、57、189 项，Imgproc 1、2、66 项。行和及平均 60/60、三通道极值 24/24，F32 掩码复制及 NaN 替换各 6/6、轮廓 3/3 达标。1080p C3 释放再创建与交替形状各 2/3 超限，同形状复用 0/3。8 项 Core 连续超限，其中 5 项与水平翻转相关。首组三轮 Pipeline 103/144 行 CV 超过 3%，无通过单项，复用相同程序补测。
- `57a4df8` 直接对照两机均为 EPYC 9V74。行和与平均共 120/120、C3 极值 48/48、掩码复制 12/12、轮廓 6/6 达标，patchNaNs 1/12 超限。但 640×480、1920×1080 的 C3 行平方和在两个线程设置下 24/24 超限，配对比 1.361–1.389。单变量 Mat 的两机均未出现这一连续回退。平方和仍走每块提取、转 long double 的通用分支，拒绝此版本作为最终候选。
- U8 C1/C3 平方和改为每通道保留向量累加器，每 32,768 个像素内归并至 64 位整数。全 255 输入的块和不超过 2,130,739,200。测试覆盖 32,767、32,768、32,769、66,561 列，跨越 32 位总和上限并包含尾部。M5 先结束原候选补测，再编译修正版。
- 首版完整 Linux 计时为 EPYC 9V45。C3 按行平方和四项再度 12/12 超限，配对比 1.401–1.476，行和、平均、极值、掩码复制、patchNaNs 和轮廓均未超限。完整 Core 和 Imgproc 另有稀疏 findNonZero、boundingRect 等重复超限，数据保留在首版报告。
- `57a4df8` 三平台 6 个作业通过。M5 六对中轮廓中位比 0.740，直接对照中位比 0.895、1/3 超限。1080p C3 释放再创建和交替形状各 5/6 超限。Pipeline 同二进制复测 74/144 行 CV 超过 3%，仅 PF5 热缓存通过。首版 60 份门禁重放的判定一致，三组 Pipeline 可逐字节重建。修正版优化开关上游各 44/44。
- 分块修正版通过 ARM64 的 24 个 Core 和 1 个 Imgproc 专项，完整 Core、Imgproc 模块通过。开始对照 `5aded64`、`401ce9c` 与 `57a4df8`，最后一组隔离平方和改动。
- `898c8e0` 启动[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49498931886)、[完整 Linux 测量](https://github.com/zihaomu/cvh/actions/runs/49498926038)、[两机直接对照](https://github.com/zihaomu/cvh/actions/runs/49498937614)与[两机平方和隔离对照](https://github.com/zihaomu/cvh/actions/runs/49498948658)。本地 Release ON 29/29，直接包含、移位安装各 3/3。`cvh-0.1.0-898c8e0647af.tar.gz` 的 SHA-256 为 `a855dc58de9819909e83fddc22b34255dac30b8c134e080ab211b71b501cc7ed`，独立重建一致。
- `898c8e0` 固定远程完整提交 FetchContent 3/3。Release OFF 23/23，ASan/UBSan 24/24，转译 x86-64 6/6，独立头文件、ODR 与安装消费 15/15。完成本轮所有本地测试构建后，在独立且干净的候选工作区测量 M5。
- `898c8e0` 对 `57a4df8`，两台 EPYC 7763 的四项 C3 按行平方和全达标，配对中位比 0.181–0.203，十个 C1/C3 用例共 60/60 达标，920 项校验和与调度相同。对 `401ce9c`，Xeon 8573C 与 EPYC 7763 的行和与平均 120/120、行平方和 60/60、C3 极值 48/48、掩码复制 12/12、轮廓 6/6 达标。1080p C3 释放再创建分别为 70 → 68 ns、71 → 69 ns。各机器独立判定。EPYC 的 patchNaNs 有 1/6 超限，三个尺寸的 sqrBoxFilter 均连续超限。Xeon 仍有一项 C3 transpose 连续超限。
- M5 主测 Core 超限 102、46、85 项，Imgproc 4、72、13 项。1080p C1 默认线程按行平方和和连续 Mat 拷贝三轮超限。保留原始结果，除逆序和上轮产品外，再用保留的 `57a4df8` 与 `898c8e0` Core 二进制做三轮配对。Pipeline 21/144 行 CV 超过 3%，7 个单项达标。
- `898c8e0` M5 对正式基线的 1080p C1 默认线程平方和 6/6 超限，对上轮产品的两种线程设置合计 6/6 超限。与 `57a4df8` 的独立对照，固定单线程 0.139621 → 0.167654 ms，默认线程 0.135123 → 0.164513 ms，各 2/3 超限。C1 单链点积存在循环依赖，C3 三链未出现此问题。验证现有 ARM64 U8 范数路径使用的双累加策略，x86-64 保持原实现。
- M5 双累加与 `898c8e0` 同机单变量初测，716 项校验和、调度一致。1080p C1 固定单线程 0.157583 → 0.081023 ms，默认线程 0.167971 → 0.081660 ms；640×480 与 1080p 合计 12/12 达标。32×32 中 3/6 超限，按同一标准复查两种基线。保留 Linux 已验证的实现。
- `898c8e0` 主 CI 六个作业成功，完整 Linux 主机为 Xeon Platinum 8370C。相对 `5aded64` 的 U8 行和与平均 60/60、平方和 30/30、C3 极值 24/24 达标。1080p C3 释放再创建 99 → 67 ns。三项 reshape 与一项 ROI 拷贝连续超限。双平台和诊断共 51 份判定重放一致。ARM64 双累加修正通过 5 项归约专项、完整 Core 与 ON/OFF 上游各 44/44。
- `898c8e0` 的 22 份 XML 复核完成。`742cfe4` 启动[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/49505834569)和[完整 Linux 测量](https://github.com/zihaomu/cvh/actions/runs/49505827166)。归档直接包含、移位安装、FetchContent 固定远程完整提交各 3/3，`cvh-0.1.0-742cfe43bf5e.tar.gz` 的 SHA-256 为 `cd3f78ef5cfb83689d260387bf10bcc88941efacf1b171bd1cc320a7a24c1888`，独立重建一致。
- `742cfe4` 本地 Release ON 29/29、OFF 23/23、ASan/UBSan 24/24、转译 x86-64 6/6，独立头文件、安装及 ODR 15/15。独立工作区切换至同一提交，按初测之外的原始正式基线、上轮产品和分块单链版本复核。
- `742cfe4` 的 M5 主测 Core 超限 52、40、25 项，Imgproc 9、4、14 项。行和与平均 60/60、平方和 30/30、C3 极值 24/24、掩码复制及 patchNaNs 各 6/6、轮廓 3/3 均达标。32×32 convertScaleAbs、1080p 全零 findNonZero 连续超限。Pipeline 121/144 行 CV 超过 3%，没有单项通过。保留主测并在其他计时结束后以同一二进制复查。
- M5 正反序六轮，行和与平均 120/120、C3 极值 48/48、掩码复制 12/12、NaN 替换 12/12、轮廓 6/6 达标。行平方和仅 640×480 C3 默认设置一次超限。1080p C1 固定单线程、默认设置分别为 0.145173 → 0.087742 ms、0.144322 → 0.088309 ms，12 对均达标。直接对照 `4e86ab1`，全部目标归约、掩码复制、NaN 替换与轮廓通过。1080p 全零 findNonZero 与正式基线相比 6/6 超限，1080p C3 交替创建 4/6 超限。
- `742cfe4` Linux 完整主机为 Xeon Platinum 8370C。Core 超限 57、47、19 项，Imgproc 1、0、1 项。1080p C3 同形状复用 16 → 16 ns、交替形状 98 → 66 ns、释放再创建 97 → 69 ns，9/9 达标。两项 1080p reshape 连续超限。Linux Pipeline 0/144 行超出 3% CV，PF5 热缓存与流式、PF6 流式通过单项。M5 同一程序 Pipeline 复测 48/144 行超限，PF5 热缓存与流式、PF6 热缓存通过。三个聚合 CSV 与英文报告均逐字节重放一致。
- `742cfe4` 三平台主 CI 六个作业均成功，复核 22 份 XML。GCC、Clang、Windows 各 25/25，macOS 24/24，三平台安装示例各 3/3，ON/OFF 上游各 3/3。原生 x86-64-v3 与消毒器的 Core 227/227、Imgproc 215/215。消毒器保留两项 NEON 专用检查和一个可选 HDR 样本的预期跳过。最终候选的 33 份内部判定重放一致。

### 本轮结论与后续顺序

1. [首版](../benchmark/opencv_compare/results/2026-12-15-p8-rows/README.md)的 C3 行平方和在三台 Linux 机器均回退。
   [分块版](../benchmark/opencv_compare/results/2026-12-15-p8-squares/README.md)消除了 Linux 回退，
   但 M5 大图 C1 仍变慢。[双累加版](../benchmark/opencv_compare/results/2026-12-15-p8-arm64/README.md)
   对分块版做正反序各三对，1080p C1 两种线程设置合计 12/12 达标，配对耗时中位比为 0.514、0.509。
   32×32 C1 相对分块版仍有 6/12 超限，对正式基线及上轮产品则均达标。保留两组基线，避免漏报小图成本。
2. 两个平台各 920 项校验和与上轮产品一致，F32 掩码复制两行从 Scalar 切换至 UI。
   对 `5aded64` 保留双平面颜色转换 6 项、resize 4 项以及 Linux 两项 GEMM 的既有差异。
   上游每种模式 370 行中 369 行有可对照输出，BGR 转 NV12 缺单次上游编码接口。
   Auto 下 OpenCV 耗时除以 cvh 耗时的几何均值，M5 为 0.8698，Xeon 8370C 为 0.7294。
3. 下轮优先分离 Xeon 1080p C1/C3 的 reshape 转向量视图开销，配对中位比分别为 1.456、1.472。
   M5 优先检查全零 findNonZero（6/6 超限）、32×32 convertScaleAbs（5/6）与交替形状创建（4/6）。
   保留 640×480 三通道 mean 和单通道 F32 释放再创建的 5/6 超限记录。单独复查小图平方和与 EPYC 的
   patchNaNs，避免将 Xeon 的结果外推到其他 CPU。
4. M5 分块版与双累加版使用同一对可执行文件换序复测，CPU 空闲率中位数从 67.5% 变为 77%。
   连续三次超限从 28 项降到 6 项，仍有 5 项在两个次序均重复。负载与顺序同时变化，无法据此确认单一原因。
   Pipeline 只报告设备与缓存模式对应的结果，暂不作跨设备结论。
5. [发布清单](cvh-v0.1-release-readiness-and-next-stage-plan.md)仍有四项未完成。维持独立分支，不打标签、不发布。
   P9 尚未启动，待上述回退有可验证解释后，按第 6 节评估一条真实模型输入链和一台 ARM Linux 设备。

## 12. P8.4 性能门槛设计

2026-12-17 完成[性能门槛评审与处理方案](cvh-v0.1-p8-performance-gate-design.md)。
复核四版候选的 72 份内部摘要，原判定全部复现。当时的 M5 同程序相邻计时中，
1,869/5,518 对波动超过 8%。对正式基线的 920 项里，613 项六轮均未超限，302 项超限
一至四次，4 项至少五次，另有 1 项含零计时。全零 U8 1080p C1 findNonZero 六轮均超限。

当时计划先固定换序与短调用复测方法。执行结果见第 13 节。
代码排查从 M5 全零扫描和 Xeon 8370C 的 U8 C3、F32 C1 reshape 开始。
复测优先级只用于安排排查。现有门槛、历史报告和发布状态保持不变。

### 实施记录

| 批次 | 状态 | 完成条件 |
| --- | --- | --- |
| G1 内部报告器 | 完成，本地 9 组及 Linux 双机复验通过 | 并列显示旧判定、精确阈值和数据有效性。异常数据不可误报成功，覆盖边界测试，回放四版 72 份摘要并逐项核对差异 |
| G2 测量与复测 | 完成，自动校准和分组仅用于诊断，见第 13 节 | 固定完整清单和程序摘要，验证同程序对照、换序、短调用校准和已知回退 |

G1 基于 `07da51c`。[回归测试](../test/ci/test_benchmark_report.py)覆盖旧版判定、临界值、
无效计时、清单与采样差异、跨轮漂移和异常退出。33,120 对历史计时中，原规则累计超限 3,175 次。
9 对包含零耗时，均为 M5 的 `IS_CONTOUR_CONVEX`。其余 33,111 对按精确小数计算超限 3,172 次。
[第 3 节](cvh-v0.1-p8-performance-gate-design.md#3-先堵住能错误放行的路径)列出三处边界差异。
新脚本未重写历史证据，未将精确结果用于放宽 8% 限制。

首版 `346ce60` 的[按需 CI](https://github.com/zihaomu/cvh/actions/runs/50002150785)
与 M5 首轮使用同一 CLI。省略首轮参考前缀时误读 `None_baseline.csv`，已修正默认值并补 CLI 测试。
修订版 `21e49d7` 已通过[两台 Linux 采集复验](https://github.com/zihaomu/cvh/actions/runs/50002489458)。
从原始 CSV 复算本轮[双平台对照](../benchmark/opencv_compare/results/2026-12-17-p8-gate/README.md)的
24 份摘要，逐轮判定、有效性和差异项一致。校验和与调度标签均无漂移。23 份仍有超限项。
复用 M5 首轮原始 CSV 重算，716 项可比较，原公式与精确算法均有 124 项超限。
M5 复用已核对 SHA-256 的 `5aded64`、`742cfe4` 两组程序，各与自身比较三轮，
记录全部 920 项和排除项。两种对照都仅用于验证采集和测量波动。

M5 同程序对照的 5,520 对计时均有效，校验和与调度路径无变化。基线与自身比较，
三轮分别有 152、123、378 项超限，其中 16 项三轮都超限，均为 640×480。候选与自身比较，
分别有 164、31、96 项超限，只有 1080p C3 的 PYR_DOWN 三轮都超限。两组重复项没有交集。
这说明即使连续三轮超限也不能单独证明代码回退。主测与反序补测的原始结果仍保留。

两台 Linux 均为 Xeon 6975P-C，对照 `742cfe4` 与 `21e49d7`。产品和基准 C++ 源码一致，
两侧的程序摘要不同。原规则三轮超限数分别为 28、48、30 和 22、125、59。
640×480 U8 C3 的 `NORM inf_diff_zero_project_default` 是唯一在两台机器都连续三轮超限的键。
需用单一可执行文件和相同路径的重复构建分开复查。该结果不能解释 Xeon 8370C 的 reshape 回退。

`IS_CONTOUR_CONVEX` 复用 4,096 点输入、原计时函数与校验和，另测长批次。此项只验证采样方法。
20 次调用时 180 个样本有 44 个为零。首个预跑推算的 496,630 次消除了零值，
但 180 个样本均未达到 1 ms，保留为无效。另做一次固定 1,048,576 次的独立诊断，
只改变批次大小，按相同的六对顺序各取 15 个样本。两组不合并。
固定批次的 180 个样本用时 1.139–1.266 ms，校验和均为 0。六对中位耗时差在 −0.72% 到 +0.71% 之间。
[G2a](cvh-p8-g2a.md) 据此在校准后冻结迭代数，记录批次总纳秒和调用次数，用独立样本验收。固定值仅供本例参考。

## 13. 性能门槛后续实施

从 `e2186d9` 开始。每一步单独提交并附实验记录。沿用 8% 原判定，旁路数据独立存放。
正式放行仍须满足第 12 节与发布清单。本轮不发布，不启动另行立项的 P9。
[逐步提交索引](README.md#p8-performance-work-log)提供各提交和记录的对应关系。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G2a](cvh-p8-g2a.md) 短调用与分组 | 完成 | 两侧共同校准、冻结、六对采样、原始总纳秒、完整键与校验和 |
| [G2b](cvh-p8-g2b.md) 对照与采集 | 完成 | 历史回退与修复，CI 采集后独立展示 |
| [G2b1](cvh-p8-g2b1.md) Linux 环境采集 | 双机复验通过 | 修复无可读 cgroup 配额文件的运行环境 |
| [G2c](cvh-p8-g2c.md) 分组评估 | 完成，保留诊断模式 | 同程序对照、分组与全量核对、独立评估是否启用 |
| [G3](cvh-p8-g3.md) 全零扫描 | 已限定 ARM64，Linux 回退见 G3c | M5 零块跳过、尾部与稠密路径、逐点差分、保留或回退 |
| [G4a](cvh-p8-g4a.md) 视图拆分 | 完成，原 Xeon 未复现 | 构造、赋值、尺寸存储开销、Linux 同机对照及 NORM 复核 |
| [G4b](cvh-p8-g4b.md) 视图优化 | 完成，双平台保留 | 单变量对照、共享与异常语义、保留或回退 |
| [G4c](cvh-p8-g4c.md) Linux 视图复核 | 完成，原 Xeon 型号仍待复核 | 原始基线及直接对照、NORM 与视图开销 |
| [G5a](cvh-p8-g5a.md) 目标准备 | 完成，保留尺寸比较 | 检查尺寸比较、别名、饱和、ROI 与上游逐字节差分 |
| [G5b](cvh-p8-g5b.md) 小图与创建 | 双平台保留 | 计算路径、三种创建方式及相关回归 |
| [G3b](cvh-p8-g3b.md) Linux 窄行复核 | 首版基线达标，后因 x86 稠密回退撤回 | 两台 EPYC 的全零与尾部稀疏 32×32 各 6/6 超限，修复或限定双向量范围 |
| [G5c](cvh-p8-g5c.md) Linux 小图复核 | 完成，保留 U8 处理 | 两台 EPYC 的 U8 转换、创建和对照 |
| [G3c](cvh-p8-g3c.md) 限定扫描范围 | 已撤回 x86 变更，直接对照未再连续超限 | 保留 ARM64，撤回 x86 稠密回退，复测两条基线 |
| [G6a](cvh-p8-g6a.md) CI 测试清单 | 通过，三平台共 22 份 XML | 新增三项 Core 测试，核对实测执行数及零失败、零跳过要求 |
| [G6b](cvh-p8-g6b.md) 正确性与专项 | 6 个 CI 作业通过，重点对照已归档 | 三平台、接入、M5 与 Linux 直接对照、短调用补测 |
| [G6c](cvh-p8-g6c.md) 首轮候选 | 全量未通过，已保留失败证据 | 保留 c221798 失败记录和双平台原始报告 |
| [G6d](cvh-p8-g6d.md) 重复超限归因 | 17 项已冻结，采集完成 | 独立冻结 17 个连续超限键，同一基准分别编译两版产品 |
| [G6e](cvh-p8-g6e.md) 归因结果 | 612 对已核对，隔离结果见 G6f | 核对 17 个热点的六次成对计时及两条基线 |
| [G6e1](cvh-p8-g6e1.md) 修订版原始结果 | 已归档，门槛未通过 | 保留 7040e28 的两份原始全量记录 |
| [G6f](cvh-p8-g6f.md) 默认计时隔离 | 两种构建均验证，完整复验已结束 | 恢复原程序，单独编译诊断分支，按原门槛验证 |
| [G6g](cvh-p8-g6g.md) M5 成组超限复核 | 对照完成，未重现成组退化 | 固定 21 个 640×480 C3 重复超限键，对照基线自比、两版对比和候选自比的全部 716 项，各六对，只作归因 |
| [G6h](cvh-p8-g6h.md) Pipeline 报告结论 | 已修正，双平台 CSV 逐字节一致 | 由实测表生成结论，重放两平台，保留采集原件并核对聚合 CSV 与判定 |
| [G6](cvh-p8-g6.md) 综合验收 | 复验结束，三平台 CI 通过，性能未达标，暂不发布 | 全量与跨平台验证，核对原门槛和剩余风险 |

G3 首版四向量并行。1080p 全零中位比 0.2748，32×32 全零为 1.1816（4/6 超限）。
32 列不足四个向量，不能利用合并。撤下首版，改测两个向量并保留原始结果。

G2b1 [Linux 双机复验](https://github.com/zihaomu/cvh/actions/runs/50019644106)通过。
两台 EPYC 共 612 对，无无效计时和校验和变化。配额不可读时记录为未知。

## 14. 五项性能优化

起点为 `075df85`。分步提交实现、回归测试和记录。复用现有基准，
同机比较 Release 单线程耗时，保留原数值合同与逐轮 8% 门槛。
重点用例用于评估各项改动，发布判定仍需完整证据。本轮不发布。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G7](cvh-p8-g7.md) U8 divide | 已复核，保留 | 矩阵除法、零除、半值、尾部、ROI、别名 |
| [G8](cvh-p8-g8.md) YUV 转色 | 已复核，保留 | YUV444、I420 和 NV12，步长、通道顺序和上游差分 |
| [G9](cvh-p8-g9.md) 透视变换 | 已复核，保留 | U8 Linear 坐标生成、边界、退化矩阵及逐像素验证 |
| [G10](cvh-p8-g10.md) F32 非零扫描 | 已复核，保留 | 全零、稀疏、稠密、负零及非有限值，保持行序 |
| [G16](cvh-p8-g16.md) x86 融合预处理 | 已复核，保留 | PF 系列、路径记录、逐位结果与零分配 |
| [G17a](cvh-p8-g17a.md) 按需同机对照 | 已验证 | 可选历史版本、换序、原始结果与二进制指纹 |
| [G17](cvh-p8-g17.md) 五项复核 | 复核完成，正确性通过，性能未达标 | 双平台同机基准、上游、优化开关、头文件和 CI |

## 15. 透视变换、视频解码与预处理稳定性

起点为 `12a6998`。按 [G17 剩余工作](cvh-p8-g17.md#剩余工作)执行。每个步骤独立提交并记录，保持单线程 Release、逐轮 8% 和 Pipeline 3% 波动率上限。历史结果只作定位依据。性能结论使用同机对照，暂不发布。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G18](cvh-p8-g18.md) 透视变换 | 已复核，保留 | U8 C3 真透视，坐标舍入、边界、非连续、零分母和上游差分 |
| [G19](cvh-p8-g19.md) 视频解码 | 已复核，保留 | NV12/NV21 独立步长、打包与双平面、尾部、色度复用及真实分派 |
| [G20](cvh-p8-g20.md) 融合预处理 | 已复核，保留 | PF6 补边成本、PF2/PF3 流式与 PF6 热缓存波动、零分配和逐位验证 |
| [G21a](cvh-p8-g21a.md) 重复超限专项 | 已完成三机对照 | 六个精确键的同程序和跨版本对照 |
| [G21](cvh-p8-g21.md) 内部回退 | 已复核，保留 | 同形创建、inRange、pyrUp、GEMM 打包的重复性、内部基准与对照 |
| [G22a](cvh-p8-g22a.md) Linux 滤波专项 | 已复核，其他两机未复现 | 三项高斯滤波和一项平方盒式滤波的自比与跨版本对照 |
| [G22](cvh-p8-g22.md) 双平台复核 | 复核完成，正确性通过，性能未达标 | 同机采集、完整上游与 Pipeline、CI、波动和回退判定 |

## 16. 滤波复核、PF3 与图像输入热点

基线为 `256c6f0`，按 [G22 后续优先级](cvh-p8-g22.md#后续优先级)推进。保留逐轮 8% 内部上限和 Pipeline 3% 变异系数、逐位及零分配要求。对照只在同机、同线程、同参数下比较。每步独立提交，暂不发布。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G23](cvh-p8-g23.md) 滤波历史复核 | EPYC 9V74 复现四项，Xeon 8370C 复现 C3 | 使用原基线复测完整程序，保留历史键并标明真实核尺寸 |
| [G24](cvh-p8-g24.md) PF3 | 双平台已测，M5 流式波动未通过 | RGB8 线性缩放、NCHW、逐位校验、分派与零分配 |
| [G25](cvh-p8-g25.md) Canny | 双平台验证通过 | L1、梯度方向、边界、滞后跟踪及上游差分 |
| [G26](cvh-p8-g26.md) matchTemplate | Linux AVX2 已测，M5 保留原路径 | U8 CCORR、步长、尾部和数值合同 |
| [G27](cvh-p8-g27.md) 透视变换 | Linux 提速，M5 待复核 | U8 C3 投影采样、边界及舍入，双平台对照 |
| [G28](cvh-p8-g28.md) YUY2 | 交织解码提速，双平面问题由 G29b 修复 | 交织 4:2:2 解码、步长与尾部、真实 ISA |
| [G23b](cvh-p8-g23b.md) 高斯滤波 | 两机直接对照均通过 | 5×5 U8 C1、C3、C4，步长、边界、等值及实际分派 |
| [G23c](cvh-p8-g23c.md) 平方盒式滤波 | 双平台目标耗时下降 | 3×3 U8 C1 转 F64，归一化、边界、别名和校验和 |
| [G29a](cvh-p8-g29a.md) 高斯 ROI 分派断言 | 修正后六个 CI 作业全部通过 | 核对父图像扩展、隔离 ROI 及向量阈值，保留逐字节比较 |
| [G29b](cvh-p8-g29b.md) AVX2 双平面复核 | 两机 72 对及最终 36 对均未超限 | 两台 Linux 的 NV12、NV21 六组各 6/6 超限，复查 YUY2 及 I420 |
| [G29](cvh-p8-g29.md) 双平台复核 | 复核完成，正确性通过，性能未达标 | 校验和、上游、CI、内部逐轮与 Pipeline 稳定性 |


## 17. 逐像素运算与稳定性

基线 `6d17148`。延续 [G29](cvh-p8-g29.md) 的测量方法，每项独立提交并附专项记录。保留原有数值合同、内部 8% 上限、Pipeline 3% 变异系数与逐位、零分配要求。两端各自同机比较，失败实验记录后撤回。暂不发布。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G30](cvh-p8-g30.md) applyColorMap | 双平台验证通过，JET 耗时下降 | 内置色表全灰度对照、ROI、别名、上游与分派 |
| [G31](cvh-p8-g31.md) remap | 双平台各 18 对均未超限 | U8 C3 浮点线性映射，边界、分数舍入、尾部、步长 |
| [G32](cvh-p8-g32.md) bilateralFilter | 双平台各 18 对均未超限，仍慢于上游 | U8 C1 直径 5，权重、累加顺序、边界与布局敏感性 |
| [G33](cvh-p8-g33.md) F32 GEMM | 实验完成，未保留候选 | M5 分离 512 方阵打包与计算，保留有重复证据的改进 |
| [G34](cvh-p8-g34.md) Pipeline | AVX2 提速，稳定性未达标 | PF6 填充与输出，复核慢样本、实际分派、逐位与零分配 |
| [G35](cvh-p8-g35.md) 双平台复核 | 复核完成，正确性通过，性能未达标 | 三平台 CI、上游、内部六对、Pipeline、剩余瓶颈与发布判定 |


## 18. 高斯滤波、转置、矩阵乘法与计时稳定性

以 `e2cea97` 为基线，延续 [G35](cvh-p8-g35.md) 的四项优先工作。每步独立提交并附记录。继续执行逐轮 8% 上限、Pipeline 3% 变异系数、数值合同、校验和和零分配要求。所有主测和失败候选均留记录，暂不发布。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G36](cvh-p8-g36.md) 高斯滤波 | 单项和最终版 36 对、回退前对照 24 对均未超限 | Linux 5×5 U8 C3/C4 完整程序与基线对照，检查行缓冲布局、尾部、边界与分派 |
| [G37](cvh-p8-g37.md) 三通道转置 | Linux 上 U8、F32 耗时均下降 | 1080p U8、F32，字节级结果、偏移、步长、尾块与强制分派 |
| [G38](cvh-p8-g38.md) M5 GEMM | M5 实际执行 SME，端到端与已打包路径均提速 | 原 512 方阵与已打包路径、现有误差合同与实测 ISA，撤回未复现收益的实验 |
| [G39](cvh-p8-g39.md) Pipeline 稳定性 | 诊断完成，稳定性仍未达标 | 在保留原会话与阈值的前提下定位慢样本，检验 PF6 流式与实际分派 |
| [G40](cvh-p8-g40.md) 双平台验收 | 验收完成，正确性通过，性能未达标 | 三平台 CI、上游、内部六对、三会话 Pipeline、剩余风险与发布判断 |

## 19. 矩阵乘法复核、三通道转置与图像热点

以 `1a48656` 为基线。按 [G40](cvh-p8-g40.md) 的复核结果，先复测 512 方阵，再验证三通道转置、正态随机数、导数和透视采样，继续排查 Pipeline 慢样本。每步单独提交并记录结果，失败候选撤回。内部逐轮上限 8%，Pipeline 变异系数上限 3%，保留逐位校验、零分配和原数值合同。暂不发布。

| 步骤 | 状态 | 验收依据 |
| --- | --- | --- |
| [G41](cvh-p8-g41.md) Linux GEMM | 原中位回退未复现，仍有单轮超限 | 对照 `e2cea97`，分离 512 方阵端到端和已打包路径，核对分派和输出 |
| [G42](cvh-p8-g42.md) M5 转置 | M5 U8 和 F32 三对均下降 | 1080p U8 和 F32 三通道、错位、尾部、ROI、强制分派和上游 |
| [G43](cvh-p8-g43.md) Linux randn | 三台 Linux 的 U8 与 F32 各 18 对均提速 | U8 与 F32 C3 的逐值和随机数状态兼容性，同机测量 |
| [G44](cvh-p8-g44.md) Linux Sobel | 三台 Linux 的 1080p 共 18 对均提速 | U8 C1、C3、C4 到 F32 的导数、尾部、步长及边界，实测 ISA |
| [G45](cvh-p8-g45.md) M5 透视变换 | M5 三轮配对耗时比中位数下降 37.2% | U8 C3 投影、坐标和舍入、上游结果与性能 |
| [G46](cvh-p8-g46.md) Pipeline 稳定性 | 计数与缓冲区对照完成，稳定性未达标 | 保留三会话原判，复查频率、缓存、调度和线程计时证据 |
| [G47a](cvh-p8-g47a.md) 测试清单 | 已核对 XML，头文件 CI 通过 | 逐项核对新增的 1 个 Core 和 2 个 Imgproc 测试，保持失败及跳过为零 |
| [G47](cvh-p8-g47.md) 双平台复核 | 验收完成，正确性通过，性能未达标 | 完整 Auto、强制路径、内部六对、Pipeline、三平台 CI 与发布判断 |
