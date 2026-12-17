# P8 G4c Linux 视图与归约复核

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[直接对照](https://github.com/zihaomu/cvh/actions/runs/50021497143)比较 `a1e8dfe` 和 `6b3fc24`。每台机器在同一 runner 内交替六对，表中为候选耗时除以基线耗时的配对中位数。

| 主机 | 1080p U8 C1 | U8 C3 | F32 C1 | 单独赋值范围 | 默认设置 NORM |
| --- | --- | --- | --- | --- | --- |
| [EPYC 7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4c/linux-view/controls-linux-1/compare/pairs.csv) | 0.9689 | 0.9710 | 0.9717 | 0.8616–0.8623 | 0.9965 |
| [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4c/linux-view/controls-linux-2/compare/pairs.csv) | 0.9739 | 0.9512 | 0.9659 | 0.744–0.749 | 1.0012 |

两台主机的三种 reshape 共 36 对，NORM 两种线程设置共 24 对，均无超限。相同二进制对照 60 对也均未超限。分项计时 216 对有 7 次超限，全部重点用例 552 对有 7 次超限。合计 828 对均有效，校验和未变化。保留 G4b。

较早的[原始基线对照](https://github.com/zihaomu/cvh/actions/runs/50021053908)比较 `5aded64` 与 `a1e8dfe`。在 [EPYC 9V45](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4c/linux-prior/controls-linux-1/compare/pairs.csv) 和 [EPYC 7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g4c/linux-prior/controls-linux-2/compare/pairs.csv) 上 reshape 和 NORM 均未超限。全部 828 对有效、无校验和变化，分项、同程序、重点对照各有 22、1、69 次超限。

两台主机的 32×32 全零和稀疏尾部扫描均 6/6 超限，转到 G3b。EPYC 7763 有 6 个交替创建或释放再创建键 6/6 超限，纳入 G6。两次 CI 的主机不同，不能直接比较绝对耗时，也不能据此确认 Xeon 8370C 和 6975P-C 的历史问题已经消失。
