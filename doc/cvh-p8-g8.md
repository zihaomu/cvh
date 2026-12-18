# P8 G8 x86 YUV 解码

2026-12-18 · [五项性能优化](cvh-v0.1-p8-correctness-and-release-plan.md#14-五项性能优化)

I420 此前逐像素计算平面地址，NV12 与交织 YUV 逐个输出通道转换。
新增基于 OpenCV UI 的 x86 16 像素块。420 用 20 位定点 BT.601 常量，按色度行计算起点，
支持第二个平面从物理行中部开始。交织 YUV 使用原浮点系数并保持正半值向上舍入。
保留 ARM64 既有 NEON、强制标量、非目标平台与不足一块的尾部。

[专项](../test/imgproc/internal/cvtcolor_dispatch_test.cpp)覆盖非连续输入、奇数偏移、通道互换、
NV12/NV21、I420/YV12、交织 YUV 和小于向量宽度的输入。Release 开启、关闭优化和转译 x86_64
各 46/46。实测调度使用 OpenCV UI 标签，不从编译架构推断实际指令。
同步 Imgproc 计数为 216。原生 Linux 性能与全量差分在 G17 核对。
