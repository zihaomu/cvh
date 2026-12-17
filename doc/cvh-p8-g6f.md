# P8 G6f 从默认构建中隔离诊断计时

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[双基线复查](cvh-p8-g6e.md)中，多个正式测试连续超限的热点在同基准下接近持平。检查发现关闭配对计划时仍会经过调度包装，公共计时函数也有额外参数，可能影响模板实例化与编译结果。只在专用程序中启用这些功能。

- 默认 CMake 程序保留原有计时入口和 GEMM 选项，省去诊断计划、额外计时缓冲和布局拆分代码。
- `benchmark/internal/build_revision.sh` 显式传入 `CVH_BENCHMARK_PAIRED_TIMING=1`。配置指纹包含该标志，采集脚本识别普通二进制时提示使用专用构建。
- 将两个内部基准源和公共计时头分别按宏选择分支。默认源码与 `742cfe4` 逐字节相同，诊断源码与 `7040e28` 逐字节相同。产品头文件、迭代数、完整清单、8% 判定和校验和均不变。

本地 Release 快速测试普通模式分别输出 416 和 67 行，未产生原始批次旁路文件，二进制不含计划环境变量和布局操作名。专用程序可输出三行 quick 布局数据。[视图自比](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6f/reshape/pairs.csv)与[凸性自比](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6f/convex/pairs.csv)合计 24 对有效，校验和一致，前者有 3 次单轮超限。16 项脚本测试通过。公共计时函数也用于上游对照，因此重新采集两台主机的全部报告。
