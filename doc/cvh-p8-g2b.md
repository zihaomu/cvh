# P8 G2b 历史回退识别与采集检查

2026-12-17 · [执行计划](cvh-v0.1-p8-correctness-and-release-plan.md#13-性能门槛后续实施)

在 M5 使用同一套计时程序源码、AppleClang 21、C++17、Release、单线程和相同输入。
[构建脚本](../benchmark/internal/build_revision.sh)只取指定提交的 include，
保留程序摘要、编译选项和源码指纹。每对比较共用校准参数，不同对照组分别校准。

| 1080p U8 C1 默认线程行平方和，相对 5aded64 | 8% 超限 | B/A 中位数 | 采集用时 |
| --- | ---: | ---: | ---: |
| [898c8e0](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2b/known-slow/pairs.csv) | 6/6 | 1.1635 | 40.63 s |
| [742cfe4](../benchmark/opencv_compare/results/2026-12-17-p8-followup/g2b/known-fixed/pairs.csv) | 0/6 | 0.5742 | 41.29 s |

每组覆盖五个尺寸和通道组合，每侧 15 个样本，三对正序及三对反序。60 对无无效计时或校验和差异。
已知慢例的六次超限均检出，修复组未误报。这只验证一个回退和一个修复。

```bash
a=$(benchmark/internal/build_revision.sh 5aded64)
for rev in 898c8e0 742cfe4; do
  b=$(benchmark/internal/build_revision.sh "$rev")
  python3 -B benchmark/internal/paired.py --suite core_mat --baseline "$a" --current "$b" \
    --groups squares --output "build-perf-squares-$rev"
done
```

正式采集先构建双方全部套件并取 SHA-256，三对后最多按预设条件补三对。
[重放程序](../benchmark/internal/evidence.py)在产物上传后独立核对，逐轮列出数据、原判定、精确值和校验和。
`--require-pass` 在有阻断项时退出 1。普通采集只显示发布状态。独立的 `paired_controls`
按需任务收集两台 Linux 的自对照和跨版本对照。14 组本地回归、Shell 与工作流语法检查通过。
后续 CI 结果归入综合验收。
