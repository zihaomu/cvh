# cvh Pipeline 性能验证计划

**E5 尚未开始。** E0–E4 已完成，PF1–PF6 整组尚未通过 L3 门槛。
整组通过后，再在至少两类真实 ARM Linux 边缘设备上复测。
接口、数据格式与内存保证见 [Pipeline 合同](pipeline-module-design.md)。

## 已有证据

| 范围 | 已有结果与限制 |
| --- | --- |
| [v0.1 复测](p11-release.md#v01-measurements) | 2026-12-29 两台主机各 144 行通过数值验证，融合路径均无工作区和中间帧。两机各 12 种组合均未通过全部计时条件。EPYC 上优先复核 PF1、PF2 和 PF4。 |
| [合入后复测](p11-release.md#post-merge-checks) | 2026-12-27 的 M5 与 EPYC 各 144 行通过数值验证，PF1–PF6 的两种缓存模式仍未通过整组计时门槛。 |
| [P11 双平台报告](p11-release.md#pipeline-results) | 2026-12-25 的 M5 与 EPYC 9334 各有 144 行通过数值验证，融合结构通过。两机各 12 个用例与缓存模式组合均未通过完整计时门槛。 |
| [内部测量](../benchmark/results/internal/pipeline/README.md) | 对照 cvh 分阶段执行和融合执行，含内存审计、量化与 YUV 结果。 |
| [M5 基线](../benchmark/results/opencv/pipeline/stable/2026-08-18-apple-m5-report-v2.md)与[归一化查表结果](../benchmark/results/opencv/pipeline/stable/2026-08-18-apple-m5-report-lut-consumed-v2.md) | 2026-08-18 的最终候选仅 PF5 hot 通过单项门槛。1280×720 BGR8 到 640×640 RGB F32 NCHW、Nearest、实测 NEON，三轮对 OpenCV 的几何平均为 2.693×，95% 置信区间下界 2.678×。 |
| [后续双平台复测](https://github.com/zihaomu/cvh/blob/0dabec7271e8bc3a67b7b851251ec4e7eb4bc71c/doc/cvh-p8-g47.md) | G47 记录了 M5 和 EPYC 上的实际路径和波动，整组门槛仍未通过。[PR #12](https://github.com/zihaomu/cvh/pull/12) 记录后续实现和复测。 |

[当前用例清单](../benchmark/pipeline_model_input_cases.csv)只包含 PF1–PF6。
第 5 节的 PQ、PY 和边界矩阵保留为扩展要求。内部 YUV 或量化数据不能用于
宣称相对 OpenCV 完整链的加速。

## 1. 要证明的四层结论

性能结论分层关闭，不能用低层证据替代高层结论。

| 层级 | 要证明的结论 | 合法证据 |
| --- | --- | --- |
| L1 结构优势 | 少物化完整中间图、少显式临时内存、prepared run 零分配 | `PipelineInfo`、allocator hook、descriptor byte accounting |
| L2 内部融合优势 | cvh fused 比语义等价的 cvh staged 链更快 | 同一 binary、同一输入、paired checksum/tolerance、稳定多轮采样 |
| L3 OpenCV 竞争优势 | cvh fused 比最快的等价 OpenCV 完整链更快 | 独立 OpenCV backend、完整端到端链、公平预分配和线程合同 |
| L4 边缘设备优势 | 优势能跨真实 ARM Linux 边缘设备复现 | 至少两个目标设备类别、固定 governor/affinity、dated report |

L3 没有关闭时，只能说“相对 cvh staged 更快”。L4 没有关闭时，只能绑定具体开发机
型号，不能外推到“边缘设备”。

## 2. 冻结的实验假设

### H1：完整中间图消除

canonical model-input Recipe 应保持：

~~~text
execution_groups = 1
full_frame_intermediates = 0
workspace_bytes = 0
allocations_per_prepared_run = 0
~~~

OpenCV baseline 允许预创建并复用所有 Mat；比较的是每帧必须写入的逻辑中间结果和
实际运行成本，不通过故意反复分配放大 OpenCV 成本。

### H2：融合收益来自完整链，而不是单算子宣传

主指标比较：

~~~text
color? -> resize/letterbox -> normalize -> quantize? -> layout/store
~~~

不得拿 cvh 完整链与 OpenCV 单独 `resize()` 比较，也不得用某个 cvh 单算子较慢来否定
整条融合链。报告同时保留逐 stage 时间，用于解释收益来源，但最终结论只看等价的
端到端输出。

### H3：streaming 模式应放大低访存优势

同一输入反复运行的 hot-cache 模式可能掩盖中间图成本，因此每个主要 case 同时运行：

- `hot`：重复使用同一输入、输出和临时 buffer；
- `streaming`：轮换输入和输出 ring，ring 总输入字节至少为 `max(64 MiB, 2 x LLC)`；
  无法可靠检测 LLC 时固定使用至少 64 MiB。

两种模式必须独立报告，不能只选择对 cvh 更有利的一种。

### H4：指令集收益需要实际执行证据

`candidate_route`、`actual_route` 和 `observed_isa` 必须一致，才能将结果归入
对应的 NEON 或 AVX2 路径。分别记录候选内核、实际内核与回退原因。
不同尺寸、布局、插值方式和量化路径需要独立验证。

## 3. 对比实现

每个可比用例运行下表前四项。`opencv_best_valid` 是用于比较的最快有效基线。

| 实现名 | 含义 |
| --- | --- |
| `cvh_staged` | 明确阻止 canonical fusion、但保持相同数值顺序的 cvh staged reference |
| `cvh_fused_scalar` | 同一 Recipe，forced scalar direct-store |
| `cvh_fused_auto` | 同一 Recipe，正常 dispatch，并记录 actual/observed route |
| `opencv_explicit` | 预分配的 OpenCV core/imgproc 完整链，包含最终 layout/store |
| `opencv_best_valid` | 所有数值等价 OpenCV 变体中的最快者；可能是 explicit 或适用时的 `blobFromImage` |

OpenCV 的候选必须先通过数值合同，才有资格进入 `opencv_best_valid`。例如
`blobFromImage` 无法表达逐通道 stddev 或当前 letterbox/quantize 合同时，不得把它
伪装为等价 baseline；反过来，能精确表达某个 case 时必须纳入，避免只挑较慢的
OpenCV 写法。

NV12/NV21、letterbox 和 quantize 若找不到数值等价的 OpenCV 组合，只关闭 L1/L2，
不得生成 L3 speedup。报告应明确写 `not_comparable` 及原因，而不是使用不等价输出。

## 4. 公平性合同

### 4.1 构建和线程

- cvh 和 OpenCV 使用同一机器、同一编译器家族、Release、相同目标架构；
- 记录双方实际编译选项、源码 revision 和 OpenCV build information；
- 主结果固定单线程：`cvh::setNumThreads(1)`、`cv::setNumThreads(1)`；
- 多线程结果只能作为独立 secondary profile，不能混入单线程几何平均值；
- 双方 Plan、Mat、resize tables、ring buffers 和临时存储都在计时前创建；
- 主计时只覆盖 per-frame run，不包含 Pipeline `prepare()`；prepare latency 单独报告；
- output checksum/误差验证在计时区外完成，但每次测量后必须消费输出，防止优化删除。

### 4.2 输入、输出和操作顺序

- 输入字节由同一确定性生成器产生；
- 输入 format、ColorSpec、row/plane stride 完全一致；
- 输出 shape、dtype、channel order 和 NCHW/NHWC 布局完全一致；
- OpenCV baseline 必须计入最终 planar pack 或 NHWC store；
- letterbox 必须计入 resize、padding 和最终 transform 对应的全部像素工作；
- quantize 必须计入 normalize 后的 round、zero point 和 saturate；
- 所有实现使用相同 caller-owned 输出复用策略。

### 4.3 运行顺序和系统噪声

- 每个 case 至少运行 3 个独立进程 session；
- 每个 session：warmup 20 frames、每个 sample 50 frames、至少 15 samples；
- 使用固定 Latin-square 顺序轮换实现，避免总让某个实现处于更冷或更热的位置；
- 记录 CPU、OS、温度/降频状态、线程 affinity 和 governor；
- Linux ARM 主报告固定 performance governor 并绑定同一性能核；
- sample 变异系数超过 3% 时标记不稳定并重跑，不从噪声结果得出结论。

## 5. Case 矩阵

### 5.1 Packed F32 主矩阵

| ID | 输入 | 输出 | 几何 | 布局 | 目的 |
| --- | --- | --- | --- | --- | --- |
| PF1 | 1280x720 BGR8 | 640x640 RGB F32 | Linear resize | NCHW | 常见检测输入 |
| PF2 | 1920x1080 BGR8 | 640x640 RGB F32 | Linear resize | NCHW | 高分辨率相机输入 |
| PF3 | 640x480 RGB8 | 224x224 RGB F32 | Linear resize | NCHW | 分类模型输入 |
| PF4 | 1280x720 BGR8 | 640x640 RGB F32 | Linear resize | NHWC | 移动/边缘 runtime 布局 |
| PF5 | 1280x720 BGR8 | 640x640 RGB F32 | Nearest resize | NCHW | Nearest resize 路径 |
| PF6 | 1280x720 BGR8 | 640x640 RGB F32 | Nearest letterbox | NCHW | 几何 metadata 与填充 |

PF1–PF6 是“Pipeline 相对 OpenCV 完整链”第一阶段的主要宣称集。normalize 参数固定为
公开模型常见的三通道 mean/stddev，并写入 case manifest，不在看过结果后调整。

### 5.2 量化扩展用例

| ID | 输入 | 输出 | 几何 | 布局 | 目的 |
| --- | --- | --- | --- | --- | --- |
| PQ1 | 1280x720 BGR8 | 640x640 RGB U8 | Nearest resize | NCHW | U8 per-tensor direct-store |
| PQ2 | 1280x720 BGR8 | 640x640 RGB S8 | Nearest resize | NCHW | S8 per-tensor direct-store |
| PQ3 | 640x480 BGR8 | 224x224 RGB S8 | Linear resize | NHWC | 小输出和弱收益边界 |

PQ3 必须保留，即使它没有性能优势；它用于阻止只发布大图有利 case。只有 OpenCV
round/saturate 合同通过差分验证的 case 才进入 L3。

### 5.3 YUV 扩展用例

| ID | 输入 | 输出 | ColorSpec | 目的 |
| --- | --- | --- | --- | --- |
| PY1 | 1280x720 NV12 | 640x640 RGB F32 NCHW Linear | BT.709/Limited/Left | 双 plane F32 |
| PY2 | 1280x720 NV21 | 640x640 RGB F32 NCHW Linear | BT.709/Limited/Left | NV21 顺序 |
| PY3 | 1280x720 NV12 | 640x640 RGB S8 NCHW Linear | BT.709/Limited/Left | YUV + quantize |
| PY4 | 1280x720 NV21 | 640x640 RGB S8 NCHW Linear | BT.709/Limited/Left | NV21 + quantize |

另设一个经过验证可与 `cvtColorTwoPlane` 数值对齐的 OpenCV-common ColorSpec case；
具体 matrix/range/chroma 必须由独立差分结果确定，不能按 API 名字猜测。PY1–PY4 即使
无法与 OpenCV 对齐，仍保留 L1/L2 和 absolute latency 证据。

### 5.4 边界和反例矩阵

secondary profile 覆盖：

- 1x1、奇偶尺寸、非整数缩放、upscale；
- 641/1279 等 SIMD tail；
- padded/unaligned input 和 ROI；
- NHWC、Linear、非 2x 比例等 scalar fallback；
- hot/streaming 两种 cache 模式。

这些 case 不参与第一版主几何平均值，但任何超过 10% 的稳定性能回退必须单独列出，
不能从报告中删除。

## 6. 正确性门禁

性能采样之前必须按以下顺序通过：

1. `cvh_fused_scalar` 与 `cvh_staged` 使用 P1 冻结合同，逐 byte 或逐元素一致；
2. `cvh_fused_auto` 与 forced scalar 一致，并验证实际 route/ISA；
3. OpenCV 候选与独立 reference 比较，而不是让 cvh 或 OpenCV 互相充当唯一 oracle；
4. 只有通过数值门禁的 OpenCV 候选进入 speedup 计算。

冻结误差原则：

- Nearest、layout 和 U8/S8 无损路径要求精确一致；
- Linear 若双方 U8 插值存在合法的 1-LSB 实现差异，F32 normalize tolerance 按
  `1 / abs(stddev[channel]) + floating_epsilon` 从输入误差传播计算，不使用事后常数；
- quantize 只有 rounding、NaN/Inf、zero point 和 saturate 合同一致时才比较；
- checksum 不一致时必须同时输出 max absolute error、max relative error、不同元素数和
  首个差异位置；不得仅关闭 checksum 继续计时。

## 7. 指标和报告

### 7.1 延迟

每个实现至少记录：

- p50、p90、p95、min、max ns/frame；
- FPS 和 MPix/s；
- 相对 `cvh_staged` 与 `opencv_best_valid` 的 paired speedup；
- 3 个独立 session 的几何平均值和 95% bootstrap confidence interval；
- prepare latency，单独于 run latency。

### 7.2 内存和执行属性

- semantic stage 和 execution group 数量；
- full-frame intermediate 数量；
- caller-owned output、workspace 和显式临时 Mat 字节数；
- prepared run allocation count；
- 基于 descriptor 的逻辑读写字节估算。

逻辑读写估算不得宣传为“物理内存只读一次”。Linux 目标设备可额外用硬件计数器记录
cycles、instructions、cache miss；只有具备 memory-controller 计数器时才报告实际
DRAM bytes。

### 7.3 路径可观察性

CSV 必须记录：

- algorithm path；
- candidate route；
- actual dispatch path；
- observed ISA；
- fallback reason；
- thread count；
- cache mode。

## 8. 接受门槛和对外话术

### 8.1 单 predicate 优势

某个精确 predicate 只有同时满足以下条件，才能公开说“快于 OpenCV”：

- 输出通过数值门禁；
- 3 个独立 session 的 median speedup 至少 1.20x；
- paired 95% confidence interval 下界至少 1.10x；
- hot 和 streaming 至少一种通过，话术必须写明模式；
- 另一 cache 模式不得稳定慢于 OpenCV 超过 10%；
- 没有通过额外线程、隐藏分配或省略 layout/store 获得优势。

### 8.2 Packed F32 家族优势

只有 PF1–PF6 满足：

- 对 `opencv_best_valid` 的几何平均 speedup 至少 1.20x；
- 没有主 case 稳定低于 0.95x；
- PF5/PF6 在 ARM 上仍须实测到原定的 NEON 路径。在支持 AVX2 的 x86 上，
  单独核对 AVX2 候选、实际分派与实测 ISA 三者一致。记录所有回退原因，
  回退数据不能用于证明对应的 ISA 路径通过。

才能使用“cvh Pipeline 在该设备的常见 packed 模型输入矩阵上整体快于 OpenCV
完整链”。否则只发布通过门槛的精确 case，不做家族级结论。

### 8.3 边缘设备优势

“边缘设备性能优势”要求 L4：至少两个 ARM Linux 设备类别重复完整 stable 测量，并且
Packed F32 家族门槛在两个设备上都成立。Apple M 系列结果可以作为 ARM 开发机证据，
但不能单独关闭边缘设备话术。

### 8.4 失败处理

- 不降低 tolerance、case 数、采样数或 speedup 门槛；
- 不删除慢 case；
- 区分算法问题、dispatch 未命中、cache 模式和 baseline 实现问题；
- 优化候选失败时保留 dated report，并从产品路径回退；
- 如果结果显示只具有内存属性而没有时间优势，就只发布 L1，不包装成 L3/L4。

## 9. Header-only 和 OpenCV 边界

[完整链基准](../benchmark/pipeline_compare_header_benchmark.cpp)与
[OpenCV 对照实现](../benchmark/pipeline_compare_opencv_backend.cpp)在独立翻译单元中
编译。`cvh_benchmark_pipeline_compare` 需要开启 benchmark 和 OpenCV 比较选项。
内部基准 `cvh_benchmark_pipeline_header` 仅依赖 `cvh::headers`。
默认配置、公开头文件和安装包均保持独立，须通过头文件、ODR、安装消费和
二进制依赖检查。

## 10. 复测与归档

按[构建、运行和聚合命令](../benchmark/readme.md#pipeline-完整链对比)运行三个独立
session。先验证输出，再预触碰所有输出页。每个 sample 在计时区外消费最后一帧，
保留所有超出变异系数门槛的记录。早期短采样和未预触碰的
[无效尝试](../benchmark/results/opencv/pipeline/stable/2026-08-18-apple-m5-invalid-sampling-attempts.md)
只供诊断。

E4 曾回退逐 lane gather 后做 NEON 归一化的实现。M5 上 PF1 hot 的耗时为
1.253 ms，标量融合为 1.049 ms，额外采样成本抵消了归一化收益。保留的
U8 查表实现与原表达式逐字节一致。详见[最终汇总数据](../benchmark/results/opencv/pipeline/stable/2026-08-18-apple-m5-aggregate-lut-consumed-v2.csv)。

复测时同步记录 cvh 和 OpenCV 的提交、工作区状态、编译器、CPU、系统、线程、
缓存模式、采样参数和命令。用新文件名保存带日期的 CSV、元数据和英文报告。
E5 启动、完成、阻塞或回退时，在本文更新状态与证据。
