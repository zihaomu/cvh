# P8 G6e 同一基准程序下的双基线对照

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[正式全量](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6/linux-x86-64/cases.csv)的 Xeon 8573C 上，12 个 F32 按列归约键连续六轮超限，配对中位比为 1.30–1.36，S32 moments 为 7.93。前一版 EPYC 7763 上相同的 13 个键也连续六轮超限。将这些热点与其他 4 个连续超限键一起按 G6d 的固定清单验证。

| 参照产品 | 同机对照 | 17 项中的超限次数 | 12 个归约键的中位比范围 | moments 中位比 |
| --- | --- | ---: | ---: | ---: |
| 5aded64 | [M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6e/residual-m5/5aded64-core_mat/pairs.csv) | 2/102 | 0.973–1.028 | 0.9980 |
| 5aded64 | [EPYC 7763](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6e/residual-base/controls-linux-1/residual-core/pairs.csv) | 2/102 | 0.961–0.987 | 1.0002 |
| 5aded64 | [Xeon 6975P-C](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6e/residual-base/controls-linux-2/residual-core/pairs.csv) | 6/102 | 0.970–1.004 | 1.0018 |
| 742cfe4 | [M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6e/residual-m5/742cfe4-core_mat/pairs.csv) | 3/102 | 0.983–1.024 | 1.0168 |
| 742cfe4 | [EPYC 9V74](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6e/residual-direct/controls-linux-1/residual-core/pairs.csv) | 6/102 | 0.999–1.010 | 1.0000 |
| 742cfe4 | [Xeon 6973P-C](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6e/residual-direct/controls-linux-2/residual-core/pairs.csv) | 23/102 | 0.979–1.128 | 1.0000 |

[原始对照](https://github.com/zihaomu/cvh/actions/runs/50034402969)和[上一产品对照](https://github.com/zihaomu/cvh/actions/runs/50034409334)各用两台 Linux 主机。612 对有效、校验和一致。仅 Xeon 6975P-C 的 32×32 repeat 在相同基准下仍 6/6 超限，中位比 1.1666。M5 两个范围检查和一个除法键相对原始基线均未超限。

统一程序后，F32 归约和 moments 未持续复现全量的倍数差距。分组和迭代数也有变化，未确定唯一原因。旧正式程序和候选使用不同计时入口，下一步恢复原有默认入口，将诊断包装留给专用编译，再完整执行原始判定。
