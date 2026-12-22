# P8 G47a 同步头文件测试清单

2026-12-22 · [执行计划第 19 节](cvh-v0.1-p8-correctness-and-release-plan.md#19-矩阵乘法复核三通道转置与图像热点)

[首次 CI](https://github.com/zihaomu/cvh/actions/runs/50963696864) 的 Header-only UI 作业从 XML 读取到 234 个 Core 用例和 231 个 Imgproc 用例。清单仍要求 233 和 229，精确计数检查失败。下载该作业的两份 XML 后，确认新增用例如下。

| 模块 | 用例 | 覆盖内容 |
| --- | --- | --- |
| Core | `normal_c3_preserves_samples_and_engine_across_rows` | [G43](cvh-p8-g43.md) 的正态分布及引擎状态 |
| Imgproc | `sobel_avx2_preserves_roi_edges_and_channel_tails` | [G44](cvh-p8-g44.md) 的 ROI 和通道尾部 |
| Imgproc | `neon_requires_two_safe_eight_byte_reads` | [G45](cvh-p8-g45.md) 的窄图边界及真实分派 |

这些用例都检查其他架构的回退行为。同步更新 arm64 和 x86_64 两份清单，保留零失败、零跳过和完整的 CTest 注册要求。利用 `scripts/check_ci_test_reports.py` 的读取和计数验证函数回放两份 Linux XML，新清单均与执行数一致。macOS 托管作业首次未分配到运行器，完整 CI 需重新调度。

本次仅改测试清单和文档，产品、基准及工作流均未改变。性能采集继续使用 `c0e16e0`。最终 CI 记录见 G47。
