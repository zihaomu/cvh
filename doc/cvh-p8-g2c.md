# P8 G2c 同程序对照与分组取舍

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

**保留原流程，分组只作诊断。** 在 Apple M5 的同一 Release 程序上先整套再分组，
各单独运行一次 AB。双方均用 1 线程、stable、预热 2 次、20 次调用、5 个样本。
[采集环境](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2c/environment.txt)记录外接电源和负载。

| 套件 | 每组项数 | 后者慢超 8% | 任意方向差异超 8% | 无效中位数 | 用时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Core](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2c/core_mat-control-0/pairs.csv) | 716 | 141 | 444 | 0 | 49.84 s |
| [Core](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2c/core_mat-control-180/pairs.csv) | 180 | 262 | 379 | 0 | 58.34 s |
| [Imgproc](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2c/imgproc-control-0/pairs.csv) | 204 | 5 | 127 | 0 | 53.21 s |
| [Imgproc](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2c/imgproc-control-68/pairs.csv) | 68 | 28 | 72 | 0 | 55.95 s |

完整键、像素数、元素数、状态均与冻结清单一致，两种分法的 inventory.csv 逐字节相同。
用较大耗时除以较小耗时判断双向波动，超限项从 571 降至 451。原方向的超限项从 146 增至 290。
总用时增加约 11%。两次顺序和负载未隔离，本实验只能淘汰默认启用方案，不能估计长期误报率。

另以 `742cfe4` 的同一可执行文件执行[长批次六对](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2c/self-focus/pairs.csv)，
覆盖 reshape、NORM 和行平方和共十项。60 对中有 12 对超限，首对占 10 对，未发现无效计时、
校验和或调度变化。已知慢版本和修复版本见 [G2b](cvh-p8-g2b.md)。
长批次能避免短调用落在零读数上，不能单独解决主机负载和顺序偏差。

复现时将同一程序同时传给 `paired.py` 的 `--baseline` 和 `--current`。
整套选 `--rounds 1`，分组另传表中 `--group-size`。专项使用
`--suite core_mat --groups reshape norm squares`，按原始批次文件重新计算中位数和判定。
