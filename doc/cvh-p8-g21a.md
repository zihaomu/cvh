# P8 G21a 六个重复超限用例的同程序对照

2026-12-18 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#15-透视变换视频解码与预处理稳定性)

## 用例与执行

[G17](cvh-p8-g17.md) 的五次以上重复超限涉及六个键。沿用 [paired.py](../benchmark/internal/paired.py) 与 [focus.csv](../benchmark/internal/focus.csv)，保留原始工作量清单和现有分组。新分组覆盖以下键。

- g17_core_mat 包含三种 C1 同形创建、640×480 U8 C1 矩阵边界 inRange 和 F32 128 方阵 B 打包。
- g17_imgproc 包含 640×480 U8 C1 的 pyrUp 高斯五点索引预计算。

按需 paired_controls 在两台 Linux 机器分别用候选自比、候选与基线对照。每个精确键校准批次至至少 1 ms，六轮换序，每侧 15 组。输出保留原始批次、指纹、校验和和调度信息。自比用于区分程序变化与测量波动，不替代正式逐轮上限。

新增精确键和用例数的单元测试。19 项 CI 脚本测试全部通过。原生双机与 M5 结果由 G22 归档。
