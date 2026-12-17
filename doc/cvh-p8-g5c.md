# P8 G5c Linux 小图与创建复验

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[独立双机对照](https://github.com/zihaomu/cvh/actions/runs/50022503697)比较 `8e9b252` 和 `eac43e5`。固定 GCC Release、同机、同基准、原有调度设置，连续采集六对。表中为候选耗时除以基线耗时的中位数。

| 主机 | 32×32 C1 | 640×480 C1 | 640×480 C3 | 1080p C3 |
| --- | --- | --- | --- | --- |
| [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g5c/linux-clamp/controls-linux-1/compare/pairs.csv) | 0.7593 | 0.6875 | 0.6897 | 0.6897 |
| [EPYC 7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g5c/linux-clamp/controls-linux-2/compare/pairs.csv) | 0.7285 | 0.6985 | 0.6976 | 0.6970 |

U8 convertScaleAbs 48 对均未超限，F32 对照 12 对也未超限。包括三种创建、mean 和 patchNaNs 在内的 552 对有 16 次超限，没有重点键达到 5/6。另有分项 216 对中 3 次超限，同程序对照 60 对无超限。828 对均有效且校验和一致。保留 G5b，继续以原始基线与上轮产品分别复核。
