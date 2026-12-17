# P8 G6g M5 三通道重复超限复核

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

在 `6117e29` 的正式复验中，M5 有 27 项至少五轮超限。其中 21 项是 640×480 U8 C3，
均来自 Core，均只在第二至六轮超限。先固定这 21 个键，再采集三组完整 Core 诊断。
[逐项表](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6g/watch.csv)同时保留正式与诊断的比值和超限次数。
每项先取六个配对比值的中位数，再在 21 项之间取中位数。

| 组别 | 716 项合计超限 | 21 项超限 | 21 项中位比 | 全部 716 项中至少五轮超限 |
| --- | ---: | ---: | ---: | ---: |
| 原正式程序 | 422/4,296 | 105/126 | 1.1720 | 26 |
| [基线自比 AA](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6g/AA/pairs.csv) | 191/4,296 | 1/126 | 0.9991 | 0 |
| [两版对照 AB](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6g/AB/pairs.csv) | 228/4,296 | 5/126 | 1.0150 | 0 |
| [候选自比 BB](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6g/BB/pairs.csv) | 103/4,296 | 0/126 | 0.9994 | 0 |

A 是 `5aded64`，B 是 `7040e28`，B 与 `6117e29` 的产品头文件相同。
以 `6117e29` 的 `benchmark/internal/build_revision.sh` 构建两个版本，使用同一份专用计时源码。
运行 `paired.py --suite core_mat --rounds 6`，依次将两侧程序设为 AA、AB、BB。
整套运行，不拆组。单线程 Release，预热 2 次，每个样本 20 次调用，每轮取 5 个样本。
每组内部交替顺序，用批次总纳秒计算。程序摘要、逐批次数据、清单与[负载](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6g/host.txt)可复查。

12,888 对原始数据均有效，校验和无变化。AB 有两个掩码复制调度标签改变。
三组内部都能测到单次超限，均未重现 21 项的成组退化。正式与诊断的编译、程序布局、
计时方式和运行时段有差异，不能据此认定硬件、计时器或某个算子是唯一原因。
继续保留正式失败，诊断数据只用于确定排查范围。
