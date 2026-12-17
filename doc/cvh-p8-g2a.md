# P8 G2a 短调用校准与分组计时

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[配对采集器](../benchmark/internal/paired.py)从已冻结的 stable 清单读取完整键，
将[重点清单](../benchmark/internal/focus.csv)解析到实际执行顺序。C++ 再次比对键和耗时，
直接记录每批总纳秒。普通内部比较仍使用原参数和 v2 CSV。旁路的中间行使用 paired 模式，
不能作为正式报告的输入。

无选组时按 `--group-size` 依次遍历全套，默认三轮。指定分组时，先在两侧预跑，
以较快一侧最短样本为依据，迭代数向上取二的幂，最多六次校准，目标 2 ms。
未达到 1 ms 时拒绝采集。参数冻结后执行 AB、BA 各三对，每侧预热两次并采 15 个样本。
任何一批不足 1 ms 时该对无效。判断使用总纳秒，单次整数纳秒不参与判定。

不计时的用例保留初始化和执行顺序。实测只执行两次会改变三项 ACCUMULATE_WEIGHTED 的
校验和，现已同 RANDU、RANDN 一样保留 102 次调用。每侧逐轮检查所有支持项的校验和和路径。
共同输入依据为固定生成器、完整键、像素与元素数及同侧结果校验和，尚未直接散列每个输入缓冲区。
日志保留路径标签，未记录实际 ISA。诊断退出成功只表示采集完成。

```bash
bin=build-bench-headers-quick/cvh_benchmark_imgproc_header
python3 -B benchmark/internal/paired.py --suite imgproc --baseline "$bin" --current "$bin" \
  --groups convex --output build-perf-convex-control
python3 -B -m unittest discover -s test/ci -p 'test_*.py'
```

M5 AppleClang Release 同程序冒烟测试从 1,048,576 调到 2,097,152 次。180 个样本全部超过 1 ms，
六对均有效，204 项校验和与调度标签均与上轮候选一致。测试期间另有旧基准运行，
不据此作性能结论。已通过 13 组自动化测试。[原始数据](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2a/batches.csv)
与[元数据](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2a/meta.json)保留预跑和正式诊断的区别。
