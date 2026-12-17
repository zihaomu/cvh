# P8 G6c 保留首轮候选的全量失败记录

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

本批固定 `5aded64` 与 `c221798`。首三轮有超限，复用原程序补 BA、AB、BA，未重跑以筛选结果。[Linux 采集](https://github.com/zihaomu/cvh/actions/runs/50023565213)已完成，性能放行失败。此候选后续因[稠密扫描回退](cvh-p8-g3c.md)撤回 x86 改动。

| 主机 | Core 各轮超限 | Imgproc 各轮超限 | 总超限 | 无效计时 | 至少五轮超限的键 |
| --- | --- | --- | ---: | ---: | ---: |
| [Apple M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6c/apple-m5/cases.csv) | 80、163、59、41、247、66 | 32、1、15、20、5、17 | 746 | 1 | 1 |
| [Linux EPYC 7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6c/linux-x86-64/cases.csv) | 48、51、36、46、39、34 | 5、2、3、6、4、6 | 280 | 0 | 14 |

M5 首轮 IS_CONTOUR_CONVEX 基线为零。相对原始基线，每轮 10 个 Imgproc 校验值变化，Linux 另有两个 GEMM。对照 `742cfe4` 在各平台归档的输出，920 项全部一致。M5 以单一程序自比时超限 43/276，直接对照上轮产品超限 28/276，均无无效计时和校验和变化。

Linux 12 个 F32 按列归约键连续慢约 2.07 至 2.42 倍，S32 点集 moments 为 5.14 倍。另一个连续超限项是小图 repeat。M5 仅 640×480 U8 C3 矩阵范围检查有 5/6 超限。保留这些记录供修订版对照。

上游 Auto、UI、Scalar 各 369 个支持项，另保留不支持的 BGR2NV12。OpenCV 耗时除以 cvh 耗时的 Auto 几何均值，M5 为 0.8702，EPYC 为 0.7222。Pipeline 各 144 行均逐位匹配，M5 有 61 行变异系数超过 3%，Linux 为 0。两边的 Pipeline 聚合表和报告均可逐字节重放。
