# P8 G2b1 Linux 配额采集兼容性

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[首次双机采集](https://github.com/zihaomu/cvh/actions/runs/50019481745)均通过 14 项测试，
随后因主机没有 `/sys/fs/cgroup/cpu.max` 而中断。此次没有可用性能数据。

按需工作流现先检查配额文件可读性。不可读时明确写入 `quota=unknown`，
继续记录 CPU 型号、可用处理器数、运行机和编译器。缺少计时报告时仍按不完整采集报错。
YAML 解析和所有内联 Shell 的语法检查通过，远端复验结果见第 13 节。
