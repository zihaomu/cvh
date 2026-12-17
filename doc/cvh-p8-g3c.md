# P8 G3c 撤回 x86 扫描改动

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

上一候选 `c221798` 在两条基线上的结论不同。以下均为 Linux 同机单线程六对计时，未将各机器绝对耗时合并。

| 对照 | 结果与证据 |
| --- | --- |
| [原始基线 5aded64](https://github.com/zihaomu/cvh/actions/runs/50022795314) | [Xeon 6975P-C](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g3c/linux-stride/controls-linux-1/compare/pairs.csv)和 [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g3c/linux-stride/controls-linux-2/compare/pairs.csv) 上扫描 108 对均未超限。Xeon 默认 NORM 比较和同程序对照均有 2/6 超限。 |
| [上一产品 742cfe4](https://github.com/zihaomu/cvh/actions/runs/50023593584) | [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g3c/linux-direct/controls-linux-1/compare/pairs.csv) 和 [7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g3c/linux-direct/controls-linux-2/compare/pairs.csv) 的 640×480 稠密扫描分别 6/6、6/6 超限，中位比 1.1249、1.1195。1080p 分别 5/6、6/6，中位比 1.1347、1.1333。7763 上三个释放再创建键也连续超限。 |
| [只改变步长查询位置 eac43e5](https://github.com/zihaomu/cvh/actions/runs/50024702197) | [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g3c/linux-stride-only/controls-linux-1/compare/pairs.csv) 两个稠密键均 6/6 超限，中位比 1.1213、1.1324。[9V45](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g3c/linux-stride-only/controls-linux-2/compare/pairs.csv) 两项各 1/6，不能推广到全部 x86。 |

三批共 2,484 对，原始计时有效，校验和一致。G3 首版在 x86 窄行超限，G3b 修复窄行后又带来可复现的稠密回退。两项改动均限定在有正向证据的 ARM64 路径。其他平台恢复 `742cfe4` 的扫描循环。标量分支和逐点测试均保留。

用 AppleClang 分别对两种架构预处理函数体，归一化空白后 x86_64 与 `742cfe4` 一致，arm64 与 `c221798` 一致。该检查不能证明二进制计时结果，最终版本仍需执行独立复测。
