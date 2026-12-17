# P8 G4a 视图开销拆分与 Linux 对照

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

在同一内部基准增加可选 `--ops LAYOUT`，由 `paired.py --suite layout` 采集。18 个键单独计时，原 716 + 204 个发布键保持不变。15 项 Python 测试通过。

M5 的[分项数据](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4a/layout-prior/pairs.csv)对照 `5aded64` 与 `742cfe4`。在后者，1080p U8 C1、U8 C3、F32 C1 三种输入按值向量构造约 33 ns，指针构造约 23 ns，向量构造并赋值 39 ns，单独赋值约 6 ns。独立计时的中位数不能直接相加。108 对均有效，校验和一致，29 次超限。

[分配计数](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4a/allocations.csv)通过在未参与计时的头文件副本中对 `_setSize` 的 `fastMalloc` 调用计数。每种类型新建视图 1 次，第一次赋给空目标 2 次，向已存在目标重复构造并赋值 1000 次时两种重载各 1000 次，单独重复赋值为 0。向量自身的分配不在此计数内。下一步检验同存储同维数赋值时能否省掉成对原子操作，保持按值接口及对象布局。

[Linux 双机](https://github.com/zihaomu/cvh/actions/runs/50019644106)使用相同产品头文件的 `742cfe4` 与 `75122a7`。在 [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4a/linux-g2b/controls-linux-1/compare/pairs.csv) 和 [EPYC 7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4a/linux-g2b/controls-linux-2/compare/pairs.csv) 上，三个 reshape 合计分别 0/18、1/18 超限，默认线程 NORM 均为 0/6。两台主机的同程序对照另存于各自的 self 目录。未覆盖原 Xeon 机型，保留对应排查项。

32×32 U8 的目标准备约 25 ns。后者计算部分中位比 1.2449，公开入口 1.3308。仅去掉形状分配无法解释全部差异，G5 需另查计算路径。
