# P8 G6 双平台验收与发布判定

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

**三平台正确性通过，两个平台的性能门槛均未通过，保持暂不发布。** 测量提交为
[`6117e29`](https://github.com/zihaomu/cvh/commit/6117e2916ea59bb0c3d639b0d9d76be572a752e2)。
产品头文件与 `7040e28` 一致。后续只补充实验、报告生成与测试、归档和文档。
[双平台报告](../benchmark/opencv_compare/results/2026-12-17-p8-followup/README.md)提供完整清单、配置、逐轮原件和重放方法。

## 按原规则判定

基线为 `5aded64`。每台机器独立编译两侧 Release 程序，单线程，Core 716 项和 Imgproc 204 项，
每项预热 2 次、每样本 20 次、每轮 5 个样本。三轮后触发一次反序补测，顺序为 AB、BA、AB、BA、AB、BA。
逐项使用原公式。六轮中超限五次以上只决定排查优先级。

| 平台 | Core 各轮超限 | Imgproc 各轮超限 | 超限对数 | 无效对数 | 至少五轮超限 |
| --- | --- | --- | ---: | ---: | ---: |
| [M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6-final/apple-m5/cases.csv) | 57、87、80、57、89、52 | 8、2、1、11、1、6 | 451/5,520 | 2 | 27/920 |
| [EPYC 9V45](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6-final/linux-x86-64/cases.csv) | 42、26、36、19、33、58 | 4、8、6、2、6、9 | 249/5,520 | 0 | 9/920 |

M5 的凸性判断在第 2、4 轮出现零计时。第 5 轮 NORM 与第 6 轮整图克隆均由 75 ns 增至
81 ns，按精确小数恰好为 8%，旧公式均超限。精确计数为 449，仍按原判定保留 451。
两边全部 24 份分套摘要从原始 CSV 复算一致，`evidence.py --require-pass` 均返回 1。
[Linux 工作流](https://github.com/zihaomu/cvh/actions/runs/50036686664)成功表示采集结束。

### 收益和回退

以下数字均为相对原始基线的配对中位耗时比，低于 1 表示耗时减少。
与上轮产品 `742cfe4` 的直接对照见 [G6b](cvh-p8-g6b.md)。

- **M5** 的 1080p U8 全零扫描为 0.3131，32×32 U8 转换为 0.5626，两项均六轮达标。
  1080p C3 交替创建为 1.3497，五轮超限。其余 26 个重复超限键集中在 640×480。
  对其中 21 个 C3 键，[三组完整对照](cvh-p8-g6g.md)未重现成组退化。
  保留退化记录，优先区分内存状态、执行次序与算子成本。
- **EPYC** 的 1080p U8 C3 和 F32 C1 视图分别为 0.7303、0.7388，六轮均达标。
  此前在两台 Linux 主机连续超限的 12 个 F32 列归约键本次合计 5/72 超限，
  点集 moments 为 0/6。当前主机不同，无法单独量化隔离诊断计时的作用。原 Xeon 8370C 尚未复验。
- **EPYC 的优先问题** 是 F32 全零和稀疏尾部扫描。640×480 的两项比值为 1.4165 和 2.0589，
  1080p 为 1.3049 和 1.7830，四项均 6/6 超限。1080p 稀疏尾部每次多约 83.7 µs。
  [同型号的历史数据](../benchmark/opencv_compare/results/2026-12-15-p8-rows/linux-x86-64/internal/)
  中四项也都 3/3 超限，早于本轮 ARM64 改动。另有三项同形复用、128 方阵 B 打包和 S32 点集外接矩形重复超限。
  [x86 稠密回退](cvh-p8-g3c.md)已撤回。
- 诊断共复核 98 组 25,612 对原始批次，包含已知慢版本、撤回版本和自比。
  文件摘要、顺序、批次中位数和计数一致。没有无效计时或校验和变化。诊断结果未替换任何正式数据。

## 正确性和接入

[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50036692371)六个作业全部成功。
复核 22 份 XML，零失败。消毒器作业按原条件跳过两个专用 GEMM 用例及一个可选 HDR 样本。

| 检查 | 结果 |
| --- | --- |
| 本地 Apple M5 | Core 230/230，Release ON 29/29，单独重跑关闭优化的 OpenCV 差分目标通过 |
| 其他本地配置 | 同一产品头文件的 OFF 22/22、上游差分 46/46、ASan/UBSan 24/24、转译 x86_64 6/6，见 [G6b](cvh-p8-g6b.md) |
| 原生平台 | GCC、Clang C++20、Windows 各 25/25，macOS 24/24。原生 x86-64-v3 与消毒器各通过 Core 230、Imgproc 215 项 |
| 上游与接入 | 上游开关优化各 3/3。公共头文件边界通过，头文件、ODR 和安装合计 15/15。直接包含、移位安装、固定远程完整提交的 FetchContent 各 3/3 |

源码包 `cvh-0.1.0-6117e2916ea5.tar.gz` 的内嵌提交、文件清单、异目录校验和验证和独立重建均已核对。
两次 SHA-256 均为 `3bfddfbf7c6d6e3e601ba4841e10480174fd7444d85a5fcba23e9e2ff9b71a78`。
包仅在本地预检，未推送标签或发布。

## 上游和 Pipeline

各模式 369 项支持，BGR2NV12 保留为不支持。Auto 的 OpenCV 耗时除以 cvh 耗时几何均值
为 [M5 0.8755](../benchmark/opencv_compare/results/2026-12-17-p8-followup-apple-m5-opencv-upstream-performance.en.md)
和 [EPYC 0.6655](../benchmark/opencv_compare/results/2026-12-17-p8-followup-linux-x86-64-opencv-upstream-performance.en.md)。
实际观测到 47 项 NEON、10 项 AVX2，未观测的保留 unknown。上游固定 `d48bf69`，
两边均保留 dirty 标记。M5 只有原有的 .gitignore 差异，Linux 在检出目录内构建，
受版本控制文件的指纹与原始索引一致。未修改相邻 OpenCV 仓库。

相对 `5aded64`，两平台各有 6 项双平面转色与 4 项 Resize 校验和变化，Linux 另有 2 项 GEMM。
两边各有 2 项 F32 掩码复制的调度变化。相对 `742cfe4`，两平台各自的 920 项校验和与调度均一致。
Pipeline 每台 144 行均逐位匹配，CV 超过 3% 的行分别有 33、63 行。
[更正后的 M5 报告](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6-final/apple-m5/pipeline-corrected/pipeline.en.md)
有四项通过，[Linux](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6-final/linux-x86-64/pipeline-corrected/pipeline.en.md)
无通过项。两个缓存模式的家族门槛均未通过。更正过程见 [G6h](cvh-p8-g6h.md)。

本轮按计划完成测量、回退和复核。发布清单仍保留版本与标签、公开源码包、发布提交对应的
英文报告、未解释的重点回退四个未勾选项。维持独立分支，不合并、不打标签、不发布。P9 由真实应用需求另行立项。
