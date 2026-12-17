# P8 G6e1 修订版隔离计时前的双平台结果

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[Linux 完整采集](https://github.com/zihaomu/cvh/actions/runs/50025842191)与 Apple M5 均使用产品 `7040e28`，原始基线固定 `5aded64`。三对加一次反序补充，共六对。原门槛未通过。

| 主机 | Core 各轮超限 | Imgproc 各轮超限 | 超限 | 无效 | 至少五次超限的键 |
| --- | --- | --- | ---: | ---: | ---: |
| [M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/apple-m5/cases.csv) | 7、93、100、65、81、70 | 3、1、24、17、2、16 | 479 | 2 | 46 |
| [Xeon 8573C](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/linux-x86-64/cases.csv) | 35、33、32、25、28、30 | 4、4、3、1、3、2 | 200 | 0 | 20 |

M5 两次零计时均为凸性判断。M5 与上一候选的两个内部程序 SHA-256 相同。两个基线文件摘要不同，但用 `otool -s __TEXT __text` 去掉前两行后的[代码段文本摘要](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/m5-code.csv)相同。重复超限键从 1 个变为 46 个，其中 43 个是 640×480。按本次至少五轮超限筛选的 [46 项](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/m5-recurring.csv)中，各键本轮中位数除以上轮中位数再取中位，基线为 0.9309，候选为 1.0022。该组受筛选影响，不能据此推断单一原因。

同平台与上轮产品 `742cfe4` 对照，全部 920 项校验和与调度一致。Auto 对 OpenCV 的 369 个支持项中，OpenCV 时间除以 cvh 时间的几何均值在 [M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/apple-m5/auto.en.md) 是 0.8760，在 [Linux](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/linux-x86-64/auto.en.md) 是 0.7182。Pipeline 两边各 144 行逐位匹配，变异系数超过 3% 的行分别有 50 和 1。聚合表及英文报告均可逐字节重放。后续计时程序变更需独立采集，不拼接前后轮次。
