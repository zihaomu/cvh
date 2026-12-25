# cvh Pipeline 模块设计与支持合同

`cvh::pipe` 按调用顺序定义图像预处理。`prepare()` 检查类型、尺寸和布局，
选择能保持数值结果的执行方式。`run()` 显式执行。析构时不会运行处理链。

应用链接 `cvh::headers` 即可。通用入口为
[`cvh/pipeline/pipeline.h`](../include/cvh/pipeline/pipeline.h)，
[`cvh/recipes/model_input.h`](../include/cvh/recipes/model_input.h) 还提供模型输入 Recipe。
[ONNX 示例](p9-model-input.md)展示了如何直接写入推理运行时的 CPU 张量。

## 用 Mat 执行一次

`pipe(input, output)` 的一次性入口接收两个 `cvh::Mat`。下面把 BGR8 图像转换成
RGB，缩放为 224×224，按 0–255 输入范围归一化，最后写入连续 NCHW 张量。

~~~cpp
#include <cvh/pipeline/pipeline.h>

cvh::Mat preprocess(const cvh::Mat& input) {
    cvh::Mat output;
    cvh::pipe(input, output)
        .color(cvh::Color::RGB)
        .resize(224, 224)
        .normalize({123.675f, 116.28f, 103.53f},
                   {58.395f, 57.12f, 57.375f})
        .layout(cvh::Layout::NCHW)
        .run();
    return output;
}
~~~

一次性调用可以创建或调整输出。通用有序链支持二维 U8/F32 Gray、BGR、RGB，
三通道 Mat 默认按 BGR 解释。图像输出保持 packed 布局，`layout` 生成张量后
不能再接图像操作。例如，`layout(NCHW)` 后接 `resize` 会在准备时失败。

## 复用执行计划

实时循环中先用输入和输出描述创建 `PipelinePlan`，再分配工作区。
下面的例子在初始化时准备一次计划。调用方为每帧提供只读 BGR 数据和可写的
F32 张量，`bytes`、`stride` 和 `capacity` 的单位都是字节。

~~~cpp
#include <cvh/recipes/model_input.h>

cvh::PipelinePlan prepareInput(int width, int height) {
    cvh::ModelInputRecipe spec;
    spec.input = cvh::imageDesc(width, height, cvh::PixelFormat::BGR8);
    spec.output = cvh::tensorDesc<float>({1, 3, 224, 224}, cvh::Layout::NCHW);
    spec.color = cvh::Color::RGB;
    spec.mean = {{123.675f, 116.28f, 103.53f, 0.0f}};
    spec.stddev = {{58.395f, 57.12f, 57.375f, 1.0f}};
    return cvh::recipes::modelInput(spec).prepare();
}

cvh::PipelineRunInfo runFrame(
    const cvh::PipelinePlan& plan, cvh::PipelineWorkspace& workspace,
    const unsigned char* data, std::size_t bytes, int width, int height,
    std::size_t stride, float* dst, std::size_t capacity) {
    auto input = cvh::bgr(data, bytes, width, height, stride);
    auto output = cvh::nchw(dst, capacity, 1, 3, 224, 224);
    cvh::PipelineRunInfo info;
    plan.run(input, output, workspace.view(), &info);
    return info;
}
~~~

使用 `auto plan = prepareInput(width, height)` 和 `cvh::PipelineWorkspace workspace(plan)`
初始化。也可以用 `cvh::pipe(input_desc, output_desc)` 构建自定义链并调用
`prepare()`。每次运行都要匹配相同的类型、尺寸、颜色和输出布局。

## 模型输入 Recipe v1

[支持范围审计](../benchmark/results/internal/pipeline/stable/2026-08-10-p1-supported-audit.md)
记录了首版合同和实测结果。Recipe 的操作顺序固定为
`color? → resize/letterbox → normalize → quantize? → layout/store`。

### Recipe ID

| 输入 | 几何 | F32 | U8 | S8 |
| --- | --- | --- | --- | --- |
| packed BGR8/RGB8 | resize | `cvh.model_input.packed_f32` | `cvh.model_input.packed_u8` | `cvh.model_input.packed_s8` |
| packed BGR8/RGB8 | letterbox | `cvh.model_input.packed_f32_letterbox` | `cvh.model_input.packed_u8_letterbox` | `cvh.model_input.packed_s8_letterbox` |
| NV12/NV21 | resize | `cvh.model_input.yuv420_f32` | `cvh.model_input.yuv420_u8` | `cvh.model_input.yuv420_s8` |
| NV12/NV21 | letterbox | `cvh.model_input.yuv420_f32_letterbox` | `cvh.model_input.yuv420_u8_letterbox` | `cvh.model_input.yuv420_s8_letterbox` |

以上 ID 共用合同版本 1。`plan.info()` 暴露 `recipe_id`、`recipe_contract_version`
和 `recipe_fingerprint`。指纹反映输入输出描述、颜色规格、几何、插值、填充、
归一化和量化参数，便于部署时核对配置。

### 归一化与几何

`normalize(mean, stddev)` 对目标通道执行 `(x - mean[c]) / stddev[c]`。
参数来自模型配置，使用与输入像素一致的单位。先缩放后归一化和先归一化后
缩放可能因中间类型与舍入得到不同结果。融合执行必须保留原顺序的结果。

每个计划最多包含一次 `letterbox`。等比缩放取宽高比例中较小者，
内容尺寸按 `floor(size × scale + 0.5)` 取整，限制在 1 到目标尺寸之间。
奇数余量多出的一列或一行分给右侧或下侧。填充值必须有限，U8 在规划时
限制到 [0, 255]，F32 保留原值。

`plan.transform()` 提供原始尺寸、目标尺寸、实际内容尺寸、四边填充、
标称比例和实际 `scale_x/scale_y`。`sourceToTarget()` 和 `targetToSource()`
使用连续图像边界坐标，`isPadding()` 判断点是否在内容外。

### 量化

Recipe v1 对 F32 图像按张量量化到 U8 或 S8，使用以下公式。

~~~text
q = saturate(round(real / scale) + zero_point)
~~~

`scale` 必须为正且有限，`zero_point` 必须在目标 dtype 范围内。有限值使用
half-away-from-zero 舍入；NaN 映射到 `zero_point`，正负无穷分别饱和到目标类型的
最大值和最小值，有限大数也必须在转成整数前安全饱和。布局转换发生在量化之后，
因此 canonical 链为
`color? -> resize/letterbox -> normalize -> quantize -> layout/store`。

### 支持矩阵

| 维度 | v1 支持范围 |
| --- | --- |
| 交错输入 | BGR8 或 RGB8 的 `cvh::Mat` 或单平面视图，允许行填充、ROI 和非对齐数据 |
| YUV 输入 | 偶数宽高的 NV12/NV21 双平面视图，`ColorSpec` 指定 BT.601/709/2020、Limited/Full、Center/Left |
| 几何 | 目标宽高固定且为正，使用最近邻或双线性插值，支持 resize 或一次 letterbox |
| 数值 | 1 组或 3 组有限的均值与标准差，标准差非零，可按张量量化到 U8/S8 |
| 输出 | 单帧三通道，连续 F32/U8/S8 张量，布局为 NCHW 或 NHWC，使用 `cvh::Mat` 或张量视图 |
| 内存属性 | 单个执行组，无完整中间图，工作区为 0 字节，复用计划时逐帧零堆分配 |
| 执行方式 | 所有支持的组合都可用标量实现直接写入，部分交错 U8 到 F32 的计划可用 NEON 或 AVX2 |

### 外部缓冲区

`cvh::bgr` 和 `cvh::rgb` 包装单平面输入。对于双平面输入，使用
`cvh::nv12(y, y_step, y_bytes, uv, uv_step, uv_bytes, width, height, color_spec)`，
或按 VU 顺序传给 `cvh::nv21`。每个平面独立提供步幅和容量。`ColorSpec`
应与相机实际使用的矩阵、范围和色度位置一致。双平面输入仅支持上表中的融合链。
输出使用 `cvh::nchw` 或 `cvh::nhwc` 包装连续张量。

Pipeline 只处理 CPU 可访问的内存。应用负责设备采集、映射、同步和释放。
所有视图都借用调用者的存储，输入、输出和工作区必须互不重叠，且在同步运行
返回前保持有效。计划可由多个线程共享，每次并发调用须独立提供工作区、输出
和 `PipelineRunInfo`。执行已准备的计划不会为调用者扩容。

当前支持范围不含动态形状、非连续输出张量、批量多帧、逐通道量化、任意图、
多输出、设备内存导入、模型推理或后处理。推理运行时和摄像头 SDK 由应用接入。

## 执行和回退

[规划器](../include/cvh/pipeline/detail/planner.hpp) 推导每一步的输出，
核对最终描述，预建采样表和工作区布局。每个执行组可以完成一个或多个语义步骤。

- 默认 `preferFusion()` 在合法时合并操作。未匹配融合规则的普通有序链
  使用分阶段标量实现，工作区容纳中间结果。
- `requireNoFullFrameIntermediate()` 禁止生成完整帧中间图。
  `requireSingleExecutionGroup()` 要求整条链只有一个执行组。
  无法满足硬性要求时，准备失败。模型输入 Recipe 同时要求两者。
- `prepare()` 和 `run()` 通过 `cvh::Exception` 报错。需要显式检查状态时，
  用 `builder.tryPrepare(plan)` 和 `plan.tryRun(input, output, workspace.view(), &info)`。
  先检查 `PipelineStatus::ok()`，再使用结果。失败时可读取 `code()`、`stage()`
  和 `message()`。输入描述、容量、步幅、别名和工作区均受校验。

### 核对实际分派

[融合规则](../include/cvh/pipeline/detail/fusion_rules.hpp)检查格式、布局、
尺寸和采样关系。支持的 F32 路径包括 NEON 的 Nearest、Linear 和精确 2:1、
3:1 缩小，以及 AVX2 的 Nearest、相邻像素对和通用采样。具体路径还取决于
运行时能力和分派模式。量化和双平面 Recipe 保留标量直接写入。

| 接口 | 可以核对的内容 |
| --- | --- |
| `plan.info()` | 语义步骤、执行组、完整中间图、工作区大小与对齐、预计算表字节数、候选路径和内核 |
| `plan.explain()` | 调试用文本，可能分配内存，适合在初始化时读取 |
| [`PipelineRunInfo`](../include/cvh/pipeline/info.h) | 当次的 `actual_route`、`actual_kernel`、`observed_isa`、线程数和回退原因 |

工作区为零时，计划本身仍可能持有预计算表。融合减少完整中间图和重复搬运，
双线性插值仍可能多次读取同一源像素。性能结论应以实际执行记录为准。

## 测试和性能门槛

新增操作须定义输入校验、输出推导、标量参考、内存和别名规则、融合条件与回退。
[Pipeline 测试](../test/pipeline/)覆盖公开接口和执行路径。新能力进入支持范围前，
需要验证安装后的头文件、一致的错误和数值语义、示例与以下门槛。

### 正确性

- 为每个 operation 建立基础算子或独立公式 reference；
- 生成符合类型状态机的随机合法链，比较顺序 reference 与优化 plan；
- 生成非法链，检查 `prepare()` 的 stage 定位和错误类别；
- 覆盖空输入、奇偶尺寸、极小图、尾部、unaligned、ROI 和非连续 stride；
- 覆盖 NV12/NV21 的 matrix/range/chroma 组合；
- 覆盖优化 on/off、forced dispatch、scalar/NEON/AVX2 和 fallback；
- 检查一次性路径与 prepared 路径结果一致；
- 检查同一 plan 的并发执行不共享可变状态；
- 对支持面进行 sibling OpenCV differential validation；
- 运行 header、ODR、install consumer、ASan/UBSan 和非目标平台编译门禁。

随机测试解决“用户组合顺序不可枚举”的问题：生成器只产生语法合法的链，顺序
executor 给出基准结果，任何融合计划都必须与它一致。

### 内存合同

- allocator hook 证明 prepared `run()` 为零堆分配；
- canary/guard page 检查输入、输出和 workspace 越界；
- `PipelineInfo` 声明的 workspace 大小和对齐必须足够；
- Recipe 逐项验证完整中间态数量和最终 store；
- 低 workspace、错误对齐和重叠 buffer 必须稳定失败。

### 性能

按[性能验证计划](pipeline-performance-proof-plan.md)在同一主机用相同输入、
线程数和 Release 配置多轮测量。报告包括实际 ISA、耗时、工作区、完整中间图和
估计内存流量。结论只覆盖实测的设备和输入组合。参见
[内部对照及回退记录](../benchmark/results/internal/pipeline/README.md)。
