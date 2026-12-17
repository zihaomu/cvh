# P8 G6b 修订版的正确性、接入与重点性能

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

产品版本为 [7040e28](https://github.com/zihaomu/cvh/commit/7040e282de9bc79eeb7238676467f12172df0dcd)，[三平台 CI](https://github.com/zihaomu/cvh/actions/runs/50027091028)使用 `bdaf04f`，只增加清单和文档。前一个候选的工作流由本轮取代。GitHub 托管 macOS 作业首次因容量不足被取消，单独重试成功。已解析第 2 次运行汇集的全部 22 份 XML，零失败。

| 验证 | 结果 |
| --- | --- |
| 本地 M5 Release | ON 29/29，OFF 22/22，另单独重建关闭优化的上游差分，46/46。Core 230/230 |
| 其他本地配置 | ASan/UBSan 24/24，转译 x86_64 6/6，另跑扫描、数学和视图 19/19 |
| 对外接口 | 公共头文件边界检查通过，独立头文件、安装与 ODR 15/15 |
| 原生 CI | Linux GCC、Clang C++20、Windows 各 25/25，macOS 24/24。各平台安装示例 3/3，上游开关优化各 3/3 |
| 原生 x86-64-v3 与消毒器 | Core 各 230/230，Imgproc 各 215/215。消毒器的两个专用 GEMM 项和一个可选图像样本按原条件跳过 |

`scripts/check_source_archive.sh` 生成的本地源码包为 `cvh-0.1.0-7040e282de9b.tar.gz`。嵌入提交与文件清单已核对。另目录校验和再次打包的 SHA-256 均为 `c4d8eebb757e28bd24a363255a2689aac2c0b60bab9a06740a3fef974a114960`。直接包含、移位安装和固定完整远程提交的 FetchContent 各 3/3。首次下载较慢，单独测试经远端树哈希核对的 Git 缓存也通过 3/3，随后原始 GitHub 下载和构建完成。未创建发布或标签。

## 相对 742cfe4 的直接对照

[Linux 双机](https://github.com/zihaomu/cvh/actions/runs/50025852000)与 M5 分别使用同机 Release 程序。每台 46 个重点键各六对，表中为配对中位耗时比。同程序对照独立归档。未单独探测实际 ISA，保留调度标签。

| 主机 | 32×32 U8 convertScaleAbs | 1080p 全零 findNonZero | 1080p reshape 三键 | 超限对数 |
| --- | --- | --- | --- | --- |
| [M5](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6b/m5-direct/pairs.csv) | 0.5667 | 0.2893 | 0.9379–0.9576 | 3/276 |
| [Xeon 6975P-C](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6b/final-direct/controls-linux-1/compare/pairs.csv) | 0.5720 | 0.9990 | 0.7806–0.7853 | 5/276 |
| [EPYC 9V45](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6b/final-direct/controls-linux-2/compare/pairs.csv) | 0.7268 | 1.0372 | 0.7722–0.7804 | 27/276 |

修订前两台 EPYC 的 640×480 和 1080p 稠密扫描有 23/24 对超限，修订后的两台主机为 1/24。不同机型分别与本机基线比较，不能作跨主机配对。Xeon 默认 NORM 与相同程序对照各超限 2/6，EPYC 640×480 C3 同形状复用有 5/6 超限。两项保留排查。原 Xeon 8370C 未取得相同硬件。

[M5 同程序](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6b/m5-self/pairs.csv)超限 3/276。对原始基线的 [4096 点凸性长批次](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g6b/convex/pairs.csv)固定每个样本 2,097,152 次，六对有效且无超限，中位比 1.0155。长批次不替代正式零计时。共 1,386 对诊断均有效、校验和一致。
