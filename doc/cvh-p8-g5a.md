# P8 G5a 复用输出时直接比较尺寸

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

将 `math_detail::prepare_dst` 中两次返回向量的 shape 调用换成 MatSize 比较。它核对维数和各维长度。空目标、目标类型不同和形状不符仍按原流程创建，计算函数保持原样。

M5 Release 单线程，复用 `6b3fc24` 的基准二进制，六对交替。[拆分计时](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g5a/layout-g5-prepare/pairs.csv)的 32×32 U8 准备阶段中位数从 26.23 降至 4.59 ns，配对中位比 0.1777。内核和公开调用分别为 1.0084、0.9802。三项均未超过 8%。同组视图对照共 46 次超限，未修改对应实现，仍保留波动。
[原有小图与创建用例](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g5a/g5-prepare/pairs.csv)中 32×32 U8 convertScaleAbs 为 0.9677，0/6 超限。27 项共 162 对，16 次超限，单项最多 2 次。两组均无无效计时或校验和变化。

数学专项在 Release ON、ASan/UBSan、转译 x86_64 各通过 9 项。优化关闭通过 4 项，按原条件跳过 5 项 UI 测试。上游差分开关优化各通过 3 项，包括 C1/C3 带偏移视图及连续输入的逐字节比较。另核对别名、带填充输出、同总数不同维数和类型变化。保留本步修改，下一步独立评估计算部分。
