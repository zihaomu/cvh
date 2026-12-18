# P8 G17a 按需同机对照

[五项性能优化](cvh-v0.1-p8-correctness-and-release-plan.md#14-五项性能优化)需要区分当前改动和历次累积改动。按需比较的默认发布基线仍为 5aded64。显式填写 internal_baseline 时，要求完整的祖先提交 SHA，诊断结果不能代替正式发布基线。

以 075df85 为本轮对照，运行同一 Linux runner 的 Release 单线程候选套件、基线 Pipeline 稳定套件和三对 Auto 全量比较。复用内部测试保留的基线工作树，基线与候选独立编译，使用同一个上游构建。Pipeline 分别采集三次，每次涵盖两种缓存模式。算子执行顺序为 AB、BA、AB，每次预热 2、迭代 10、重复 5。保留程序指纹与完整 CSV，结果存于 candidate-linux 工件的 reference 目录。

```sh
gh workflow run ci-compare-on-demand.yml --ref codex/p8-correctness-release \
  -f release_candidate=true -f internal_baseline=075df852931891e8fc9076c939c1e2665dd12a2e
```

历史版本需支持现有 Pipeline 测量脚本与同一基准清单。此操作只采集数据，不发布。
