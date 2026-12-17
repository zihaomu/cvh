# P8 G6a 同步 Core 执行清单

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

[首个候选的头文件作业](https://github.com/zihaomu/cvh/actions/runs/50023573822/job/154202945763)失败。用本地完整 Core XML 和现有 `check_ci_test_reports.py` 核对，两种架构的旧清单都会返回 `core.executed: expected 227, got 230`。

三项新增测试分别覆盖共享视图头部刷新、U8 输出形状与别名、U8 非有限值饱和。将 arm64 和 x86_64 的 Core 精确执行数同步为 230。继续要求失败 0、跳过 0。Imgproc 保持 215，CTest 名单不变。用实测 XML 检查通过，单独改成 229 项、跳过 1 项或失败 1 项的校验输入均被拒绝。

本次仅调整 CI 清单和文档。Linux 完整计时与本地接入仍固定产品提交 `7040e28`，修订 CI 复核同一套产品头文件和测试源。
