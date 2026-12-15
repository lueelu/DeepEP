<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# 文档导航

按安装、调用、测试和开发任务选择文档。项目概览见[中文首页](../README.md)或 [English README](../readme_en.md)。

| 阅读任务 | 文档 |
| --- | --- |
| 配置环境、构建和安装 wheel | [构建指南](build.md) |
| 创建 Buffer、管理事件与资源、了解上游兼容范围 | [API 指南](api.md) |
| 使用 dispatch/combine，核对 HT/LL 的输入、权重和容量约束 | [Elastic 接口](elastic.md) |
| 使用 AllToAllV → GMM 和 GMM → AllToAllV 融合算子 | [EpGmmFused](../experiments/ep_gmm_fused/README.md) |
| 了解 MegaMoE 融合计算流程 | [MegaMoE](../experiments/megamoe/README.md) |
| 使用 MegaMoE BF16 进行推理或训练 | [BF16 接口与用法](../experiments/megamoe/README.md#bf16前向与训练) |
| 定位 Python、Host、Device 调用链 | [架构说明](architecture.md) |
| 运行 CPU 检查和 NPU 系统测试 | [测试入口](../tests/README.md) |
| 理解各测试的精度判据和 Golden | [精度说明](precision.md) |
| 配置 Python API 调用统计并读取日志 | [Python API 统计](api-statistics.md) |
| 启用 Kernel Trace 并查看日志 | [Kernel Trace 指南](kernel-trace.md) |
| 测量 kernel 耗时、解释统计和带宽 | [性能说明](performance.md) |
| 规划 benchmark 负载、读取通用结果格式 | [benchmark 工具](../benchmarks/README.md)、[结果格式](../benchmarks/results/README.md) |
| 修改代码、运行格式检查和 CI | [贡献指南](../CONTRIBUTING.md)、[开发指南](development.md) |
| 查阅依赖版本、参考来源和第三方许可 | [第三方说明](../third-party/README.md) |
